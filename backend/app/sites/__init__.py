"""Select a built-in study integration without importing code from a plan."""

from app.sites.website import Website


def site_for(name):
  if name == "website":
    return Website
  if name == "currybo":
    from app.sites.currybo import CurryBO

    return CurryBO
  raise ValueError("Unknown study adapter")


def recorded_site(manifest):
  # Historical local studies predate the adapter field. They still have to
  # pass the original provider, workflow, login and target URL checks.
  return site_for(manifest["config"].get("site_adapter", "currybo"))
