"""Instahyre one-click job application flow."""
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml
from playwright.sync_api import Locator

from .browser_session import connect_to_existing_browser
from .logging_utils import setup_file_logger

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_CONFIG_PATH = DATA_DIR / "instahyre_config.yaml"
DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "instahyre_apply.log"
VIEW_JOB_NAME = re.compile(r"^View job\b", re.IGNORECASE)
APPLY_NAME = re.compile(r"^Apply$", re.IGNORECASE)
SEARCH_RESULTS_NAME = re.compile(r"^Search Results\b", re.IGNORECASE)
SEARCH_BUTTON_NAME = re.compile(r"^Search$", re.IGNORECASE)
EXTERNAL_APPLY_JS = """element => {
    const link = element.closest('a') || element;
    const href = link.getAttribute('href') || '';
    const target = (link.getAttribute('target') || '').toLowerCase();
    let node = element;
    for (let depth = 0; node && depth < 3; depth++, node = node.parentElement) {
        if (/via\\s+company\\s+site/i.test(node.innerText || '')) {
            return true;
        }
    }
    const metadata = [
        element,
        ...element.querySelectorAll('svg, i, [class], [aria-label], [title]')
    ].map(node => [
        node.getAttribute('class') || '',
        node.getAttribute('aria-label') || '',
        node.getAttribute('title') || ''
    ].join(' ')).join(' ');
    if (target === '_blank' ||
        /external|open.?in.?new|new-window|outbound|launch/i.test(metadata)) {
        return true;
    }
    if (!href) {
        return false;
    }
    try {
        const host = new URL(href, location.href).hostname;
        return !!host && host !== location.hostname;
    } catch (_error) {
        return false;
    }
}"""
JOB_IDENTITY_JS = """element => {
    const normalize = value => (value || '').replace(/\\s+/g, ' ').trim();
    const clean = value => normalize(value
        .replace(/view job\\s*[»›]?/ig, '')
        .replace(/not interested/ig, '')
        .replace(/\\bapplied\\b/ig, '')
    );
    let node = element;
    let best = '';
    for (let depth = 0; node && depth < 10; depth++, node = node.parentElement) {
        const text = normalize(node.innerText);
        if (text.length > best.length && text.length < 2000) {
            best = text;
        }
        if (text.length >= 30 && /view job/i.test(text)) {
            return clean(text);
        }
    }
    return clean(best);
}"""


def load_instahyre_config(config_path=None):
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    search_config = config.get("search") or {}
    base_url = search_config.get("base_url", "")
    parsed_url = urlparse(base_url)
    query = parse_qs(parsed_url.query)
    hostname = (parsed_url.hostname or "").lower()
    if hostname != "instahyre.com" and not hostname.endswith(".instahyre.com"):
        raise ValueError(f"search.base_url must use an Instahyre host in {path}")
    search_term = search_config.get("term") or next(
        iter(query.get("skills", [])), ""
    )

    browser_config = config.get("camoucat") or {}
    raw_user_data_dir = browser_config.get("user_data_dir") or ""
    user_data_dir = None
    if raw_user_data_dir:
        candidate = Path(raw_user_data_dir).expanduser()
        if not candidate.is_absolute():
            candidate = (path.parent / candidate).resolve()
        user_data_dir = str(candidate)

    return {
        "config_path": path,
        "base_url": base_url,
        "search_term": search_term.strip() if isinstance(search_term, str) else "",
        "user_data_dir": user_data_dir,
        "locale": browser_config.get("locale", "en-IN"),
    }


def setup_instahyre_logger(log_path=None):
    return setup_file_logger(
        "instahyre_apply", Path(log_path) if log_path else DEFAULT_LOG_PATH
    )


class InstahyreBot:
    def __init__(self, number=10, config_path=None):
        self.applno = number
        self.applied_count = 0
        self.config = load_instahyre_config(config_path)
        self.logger = setup_instahyre_logger()
        self.page = None

    def start_apply(self):
        try:
            _, _, _, self.page, _ = connect_to_existing_browser(
                "instahyre.com", self.config["base_url"]
            )
            if self.page.url != self.config["base_url"]:
                self.page.goto(self.config["base_url"])
            self.page.wait_for_load_state("domcontentloaded")
            self.logger.info(
                "Started Instahyre apply flow with limit %s.", self.applno
            )
            self._apply_available_jobs()
        except Exception:
            self.logger.exception("Instahyre apply flow failed.")
            if self.page is not None:
                print(
                    "Instahyre stopped with an error. The browser will remain "
                    "open for inspection until you press Enter."
                )
                input("Press Enter to close the Instahyre browser: ")
            raise

        if self.applied_count >= self.applno:
            response = "applied successfully"
            print(f"Reached the Instahyre apply limit ({self.applno}).")
        elif self.applied_count:
            response = "no more applicable jobs"
            print(
                "No more Instahyre Apply controls found; "
                f"clicked Apply for {self.applied_count} jobs."
            )
        else:
            response = "no applicable jobs"
            print(
                "No Instahyre Apply controls found. Check the browser login "
                "and configured search URL."
            )
            input(
                "Instahyre browser is still open for inspection. "
                "Press Enter to close it: "
            )
        return {"response": response, "applied": self.applied_count}

    def _apply_available_jobs(self):
        seen_jobs = set()
        login_prompted = False
        search_results_attempted = False
        while self.applied_count < self.applno:
            view_buttons = self._get_controls(VIEW_JOB_NAME)
            if not view_buttons and not seen_jobs:
                for _ in range(10):
                    self.page.wait_for_timeout(500)
                    view_buttons = self._get_controls(VIEW_JOB_NAME)
                    if view_buttons:
                        break
            if not view_buttons:
                if not seen_jobs and not login_prompted and self._looks_signed_out():
                    login_prompted = True
                    input(
                        "Sign in to Instahyre in the browser, then press Enter "
                        "to continue: "
                    )
                    self.page.goto(self.config["base_url"])
                    self.page.wait_for_load_state("domcontentloaded")
                    continue
                if not seen_jobs and not search_results_attempted:
                    search_results_attempted = True
                    if self._open_search_results():
                        continue
                self.logger.info("No Instahyre View job controls remain.")
                print(
                    "No Instahyre View job controls found. Check the browser "
                    "login and configured search URL."
                )
                break

            print(f"Found {len(view_buttons)} Instahyre View job controls.")
            made_progress = False
            for index, view_button in enumerate(view_buttons):
                identity = " ".join(
                    (view_button.evaluate(JOB_IDENTITY_JS) or "").split()
                ).casefold()
                if not identity:
                    identity = f"job-{index}"
                if identity in seen_jobs:
                    continue
                seen_jobs.add(identity)

                print(f"Opening Instahyre job {identity[:100]}.")
                self._click_control(view_button)
                apply_button = None
                for _ in range(16):
                    apply_button = next(
                        (
                            button
                            for button in self._get_controls(APPLY_NAME)
                            if button.is_enabled()
                        ),
                        None,
                    )
                    if apply_button is not None:
                        break
                    self.page.wait_for_timeout(500)
                if apply_button is None:
                    self.logger.info(
                        "No enabled Apply control for Instahyre job: %s", identity
                    )
                    keyboard = getattr(self.page, "keyboard", None)
                    if keyboard is not None:
                        keyboard.press("Escape")
                    continue

                if self._is_external_apply(apply_button):
                    self.logger.info(
                        "Skipping external Apply control for Instahyre job: %s",
                        identity,
                    )
                    print(
                        "External Apply link detected; closing details and "
                        "trying the next job."
                    )
                    if not self._close_job_details():
                        self.logger.warning(
                            "Could not locate the Instahyre job-details close control."
                        )
                    continue

                print("Clicking Apply for the open Instahyre job.")
                self._click_control(apply_button)
                self.page.wait_for_timeout(800)
                self.applied_count += 1
                self.logger.info(
                    "Clicked Apply for Instahyre job %s; total=%s.",
                    identity,
                    self.applied_count,
                )
                self._close_job_details()
                made_progress = True
                break

            if self.applied_count >= self.applno:
                self.logger.info("Reached the Instahyre apply limit (%s).", self.applno)
                break
            if not made_progress:
                self.logger.info("No more Instahyre jobs have an Apply control.")
                break

    def _open_search_results(self):
        search_term = self.config["search_term"]
        if not search_term:
            self.logger.warning(
                "Instahyre has no recommended jobs and no configured search term."
            )
            return False

        results_tabs = self._get_controls(SEARCH_RESULTS_NAME)
        if not results_tabs:
            text_matches = self.page.locator("text=Search Results")
            results_tabs = [
                text_matches.nth(index)
                for index in range(text_matches.count())
                if text_matches.nth(index).is_visible()
            ]
        if not results_tabs:
            self.logger.warning(
                "Instahyre Search Results tab was not found at %s (%s).",
                self.page.url,
                self.page.title(),
            )
            print("Instahyre Search Results tab was not found; see instahyre_apply.log.")
            return False
        print(
            "Recommended jobs are empty; searching Instahyre Search Results "
            f"for {search_term!r}."
        )
        self._click_control(results_tabs[0])
        self.page.wait_for_timeout(500)

        search_fields = self.page.locator(
            'input[placeholder*="skills or title"]'
        )
        search_field = next(
            (
                search_fields.nth(index)
                for index in range(search_fields.count())
                if search_fields.nth(index).is_visible()
            ),
            None,
        )
        if search_field is None:
            self.logger.warning("Instahyre job search field was not found.")
            print("Instahyre search field was not found; see instahyre_apply.log.")
            return False
        print(f"Adding skill {search_term!r} to Instahyre search.")
        focus = getattr(search_field, "evaluate", None)
        if focus is None:
            search_field.fill(search_term)
        else:
            focus("(element) => element.focus()")
            self.page.keyboard.press("Control+A")
            self.page.keyboard.press("Backspace")
            self.page.keyboard.type(search_term, delay=75)
            self.page.wait_for_timeout(500)
            self.page.keyboard.press("Enter")
            self.page.wait_for_timeout(250)

        search_buttons = self._get_controls(SEARCH_BUTTON_NAME)
        if not search_buttons:
            self.logger.warning("Instahyre Search button was not found.")
            print("Instahyre Search button was not found; see instahyre_apply.log.")
            return False
        self._click_control(search_buttons[0])
        self.page.wait_for_timeout(1000)
        self.logger.info(
            "Searched Instahyre Search Results for %r.", search_term
        )
        print(f"Submitted Instahyre search for {search_term!r}.")
        return True

    def _get_controls(self, name):
        controls = []
        for role in ("button", "link", "tab"):
            locator = self.page.get_by_role(role, name=name)
            controls.extend(
                locator.nth(index)
                for index in range(locator.count())
                if locator.nth(index).is_visible()
            )
        if not controls:
            locator = self.page.get_by_text(name)
            controls.extend(
                locator.nth(index)
                for index in range(locator.count())
                if locator.nth(index).is_visible()
            )
        return controls

    @staticmethod
    def _click_control(control):
        if isinstance(control, Locator):
            control.evaluate("(element) => element.click()")
        else:
            control.click()

    @staticmethod
    def _is_external_apply(control):
        return bool(control.evaluate(EXTERNAL_APPLY_JS))

    def _close_job_details(self):
        close_selectors = (
            '[aria-label*="close" i]',
            'button.close',
            'a.close',
            '[data-dismiss="modal"]',
            '[ng-click*="close"]',
        )
        for selector in close_selectors:
            controls = self.page.locator(selector)
            close_control = next(
                (
                    controls.nth(index)
                    for index in range(controls.count())
                    if controls.nth(index).is_visible()
                ),
                None,
            )
            if close_control is not None:
                self._click_control(close_control)
                self.page.wait_for_timeout(300)
                return True

        keyboard = getattr(self.page, "keyboard", None)
        if keyboard is not None:
            keyboard.press("Escape")
            self.page.wait_for_timeout(300)
        return False

    def _looks_signed_out(self):
        if any(
            marker in self.page.url.casefold()
            for marker in ("/login", "/signin", "/sign-in", "/auth")
        ):
            return True
        body_text = self.page.locator("body").inner_text(timeout=3000).casefold()
        return "sign in" in body_text or "log in" in body_text
