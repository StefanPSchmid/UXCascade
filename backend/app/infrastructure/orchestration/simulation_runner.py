from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.agents.simulation_agent import SimulationAgent
from app.domain.entities.experiment import AgentRun, Experiment
from app.domain.entities.snapshot import EventSnapshot
from app.domain.repositories.agent_run_repository import IAgentRunRepository
from app.domain.repositories.experiment_repository import IExperimentRepository
from app.domain.services.persona_matrix import PersonaMatrix
from app.infrastructure.event_bus import IWebSocketManager

logger = logging.getLogger(__name__)


class SimulationRunner:
  """
  Orchestrator that runs all agents associated with an experiment in parallel.

  Follows the SimulationRunner spec in design/architecture/data-flow.md:
    Uses PersonaMatrix.generate(traits) to produce all persona × goal combinations,
    then executes them concurrently via asyncio.gather().
    Each agent task has its own independent DB session to avoid session conflicts.
  """

  def __init__(
    self,
    simulation_agent: SimulationAgent,
    experiment_repo: IExperimentRepository,
    agent_run_repo: IAgentRunRepository,
    session_factory: Any,
    ws_manager: IWebSocketManager,
  ) -> None:
    self._agent = simulation_agent
    self._experiment_repo = experiment_repo
    self._run_repo = (
      agent_run_repo  # used for the initial save of pending runs (main session)
    )
    self._session_factory = session_factory
    self._ws_manager = ws_manager

  async def run(
    self,
    experiment: Experiment,
    *,
    repetitions: int = PersonaMatrix.AGENTS_PER_PERSONA,
    sequential: bool = False,
    annotate: bool = True,
  ) -> dict[str, str]:
    """
    Run the persona × goal matrix and return failures by run ID.
    The web workflow continues to annotation. Standalone simulations can finish here.

    Parameters
    ----------
    experiment:
        The experiment entity to execute
    """
    personas = PersonaMatrix(experiment.traits).generate(repetitions)
    experiment.start()
    await self._experiment_repo.save(experiment)

    runs = []
    for persona in personas:
      # Inject the URL into the persona so SimulationAgent can access it
      persona.traits["_url"] = experiment.target_url

      for goal in experiment.goals:
        agent_run = AgentRun(
          experiment_id=experiment.id,
          persona=persona,
          goal=goal,
        )
        await self._run_repo.save(agent_run)

        runs.append(agent_run)

    failures: dict[str, str] = {}

    async def execute(run: AgentRun) -> None:
      try:
        await self._run_single_agent(experiment, run)
      except Exception as exc:
        # Provider exception messages can contain credentials or request bodies.
        failures[run.id] = type(exc).__name__
        logger.exception("AgentRun %s failed", run.id)

    if sequential:
      for run in runs:
        await execute(run)
    else:
      await asyncio.gather(*(execute(run) for run in runs))

    if failures:
      experiment.fail()
    elif annotate:
      experiment.mark_annotating()
    else:
      experiment.complete()
    await self._experiment_repo.save(experiment)
    return failures

  async def _run_single_agent(
    self,
    experiment: Experiment,
    agent_run: AgentRun,
  ) -> None:
    """
    Execute a single agent in its own independent DB session.

    Each task has its own session to avoid concurrent session conflicts.
    """
    from app.infrastructure.event_bus import EventBus
    from app.infrastructure.repositories.sqlalchemy_agent_run_repository import (
      SQLAlchemyAgentRunRepository,
    )

    async with self._session_factory() as session:
      run_repo = SQLAlchemyAgentRunRepository(session)
      event_bus = EventBus(ws_manager=self._ws_manager, agent_run_repo=run_repo)

      agent_run.start()
      await run_repo.save(agent_run)

      async def _emit_snapshot(snapshot: EventSnapshot) -> None:
        await event_bus.emit(experiment.id, agent_run.id, snapshot)

      try:
        success = await self._agent.run(
          agent_run=agent_run,
          on_snapshot=_emit_snapshot,
        )
        agent_run.complete(success=success)
      except (Exception, asyncio.CancelledError):
        agent_run.fail()
        raise
      finally:
        await run_repo.save(agent_run)
