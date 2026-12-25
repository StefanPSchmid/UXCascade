"""Constrained researcher coding vocabulary for candidate issues."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Topic = Literal[
  "navigation",
  "data_entry",
  "misunderstanding",
  "theory",
  "structure",
  "visualization",
  "missing_feature",
  "feedback",
  "other",
]
Component = Literal[
  "home",
  "campaign_list",
  "campaign_form",
  "columns",
  "options",
  "measurements",
  "objective",
  "batch_settings",
  "recommendations",
  "expansion",
  "estimate",
  "help",
  "browser_tools",
  "other",
]


class StudyIssue(BaseModel):
  model_config = ConfigDict(extra="forbid")
  steps: list[int] = Field(min_length=1, max_length=8)
  topic: Topic
  component: Component
  signal: Literal[
    "explicit_difficulty", "help_request", "three_failed_attempts", "observation"
  ]
  source: Literal["possible_interface", "agent_or_tool", "unclear"]
  quote: str = Field(
    description="Exact report or help request from final response. Otherwise empty."
  )
  observation: str
  hypothesis: str
  suggestion: str
  expected_effect: str
  upt_code: Literal[
    "A1",
    "A2",
    "A3",
    "A4",
    "B1",
    "B2",
    "B3",
    "B4",
    "C1",
    "C2",
    "C3",
    "C4",
    "D1",
    "D2",
    "D3",
    "E1",
    "E2",
    "E3",
    "E4",
  ]
  severity: int = Field(ge=0, le=4)


class StudyIssues(BaseModel):
  issues: list[StudyIssue] = Field(max_length=5)
