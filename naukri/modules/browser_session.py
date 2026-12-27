import os
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

_browser_choice = "e"
_session = None


def configure_browser(choice):
    """Choose the browser used by the shared platform session."""
    global _browser_choice
    _browser_choice = choice.lower()


def connect_to_existing_browser(domain, start_url):
    """Open a platform in the persistent NaukriBot browser profile."""
    global _session

    if _session is None:
        browser_label, channel, user_data_dir = _browser_profile()
        playwright = sync_playwright().start()
        try:
            context = playwright.chromium.launch_persistent_context(
                str(user_data_dir),
                channel=channel,
                headless=False,
                timeout=40000,
            )
        except (OSError, ValueError, PlaywrightError, RuntimeError):
            playwright.stop()
            raise
        _session = (playwright, context, True)

    _, context, _launched_here = _session
    browser_label = "Chrome" if _browser_choice == "c" else "Edge"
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
        print(f"Using {browser_label} tab: {page.url}")
    except PlaywrightError as exc:
        raise RuntimeError(
            f"Could not open {start_url} in the NaukriBot {browser_label} profile: {exc}"
        ) from exc

    return None, context.browser, context, page, False


def close_browser_session():
    global _session
    if _session is None:
        return
    playwright, context, _launched_here = _session
    try:
        context.close()
    finally:
        playwright.stop()
        _session = None


def _find_platform_page(context, domain):
    target = domain.lower().strip(".")
    for page in context.pages:
        hostname = (urlparse(page.url).hostname or "").lower()
        if hostname == target or hostname.endswith(f".{target}"):
            return page
    return None


def _browser_profile():
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise RuntimeError("Could not locate the browser profile directory.")

    if _browser_choice == "c":
        browser_label = "Chrome"
        channel = "chrome"
        profile_name = "chrome"
    else:
        browser_label = "Edge"
        channel = "msedge"
        profile_name = "edge"

    user_data_dir = (
        Path(local_app_data) / "jobautobot" / "browser-profiles" / profile_name
    )
    user_data_dir.mkdir(parents=True, exist_ok=True)
    return browser_label, channel, user_data_dir
