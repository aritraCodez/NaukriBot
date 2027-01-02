import os
from pathlib import Path
from urllib.parse import urlparse

from camoucat.sync_api import Camoucat
from playwright.sync_api import Error as PlaywrightError

DEFAULT_LOCALE = "en-IN"

_browser_config = {
    "user_data_dir": None,
    "locale": DEFAULT_LOCALE,
    "headless": False,
}
_session = None


def configure_browser(choice="camoucat", user_data_dir=None, locale=None, headless=False):
    """Configure the shared Camoucat persistent browser session."""
    normalized_choice = (choice or "camoucat").strip().lower()
    if normalized_choice not in ("camoufox", "f", "camoucat"):
        raise ValueError(
            f"Unsupported browser '{choice}'. This workspace uses Camoucat for all platforms."
        )
    if user_data_dir:
        _browser_config["user_data_dir"] = Path(user_data_dir).expanduser().resolve()
    elif user_data_dir == "":
        _browser_config["user_data_dir"] = None
    if locale:
        _browser_config["locale"] = locale
    _browser_config["headless"] = bool(headless)


def get_shared_profile_dir():
    """Return the default persistent Camoucat profile directory."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base_dir = Path(local_app_data)
    else:
        base_dir = Path.home() / ".local" / "share"
    user_data_dir = base_dir / "jobautobot" / "browser-profiles" / "camoufox"
    user_data_dir.mkdir(parents=True, exist_ok=True)
    return user_data_dir


def connect_to_existing_browser(domain, start_url):
    """Open a platform in the shared persistent Camoucat browser profile."""
    global _session

    if _session is None:
        user_data_dir = _browser_config["user_data_dir"] or get_shared_profile_dir()
        user_data_dir = Path(user_data_dir)
        user_data_dir.mkdir(parents=True, exist_ok=True)
        locale = _browser_config["locale"] or DEFAULT_LOCALE
        headless = _browser_config["headless"]

        camoucat_cm = Camoucat(
            user_data_dir=str(user_data_dir),
            persistent_context=True,
            locale=locale,
            headless=headless,
        )
        try:
            context = camoucat_cm.__enter__()
        except Exception as exc:
            raise RuntimeError(
                f"Could not launch Camoucat with profile '{user_data_dir}': {exc}"
            ) from exc
        _session = (camoucat_cm, context, True)

    _, context, _launched_here = _session
    try:
        page = _find_platform_page(context, domain)
        if page is None:
            page = next(
                (candidate for candidate in context.pages if candidate.url == "about:blank"),
                None,
            )
            if page is None:
                page = context.new_page()
            page.goto(start_url, wait_until="domcontentloaded", timeout=40000)
        page.bring_to_front()
        print(f"Using Camoucat tab: {page.url}")
    except PlaywrightError as exc:
        raise RuntimeError(
            f"Could not open {start_url} in the shared Camoucat profile: {exc}"
        ) from exc

    return None, context.browser, context, page, False


def close_browser_session():
    global _session
    if _session is None:
        return
    camoucat_cm, _context, _launched_here = _session
    try:
        camoucat_cm.__exit__(None, None, None)
    finally:
        _session = None


def _find_platform_page(context, domain):
    target = domain.lower().strip(".")
    for page in context.pages:
        hostname = (urlparse(page.url).hostname or "").lower()
        if hostname == target or hostname.endswith(f".{target}"):
            return page
    return None
