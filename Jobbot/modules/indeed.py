"""
Indeed Auto-Apply Bot
---------------------
Automates job applications on Indeed using the shared Camoucat browser session
and the shared QuestionAnswerer engine (user_data.json, learned_questions.json,
semantic matching, and TensorFlow intent fallback).
"""
import os
import re
import time
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path
from urllib.parse import urljoin, urlparse

import yaml

from .browser_session import connect_to_existing_browser
from .logging_utils import setup_file_logger
from .question_agent import DATA_DIR, QuestionAnswerer, resolve_answer_value

DEFAULT_CONFIG_PATH = DATA_DIR / "indeed_config.yaml"
DEFAULT_LOCK_PATH = Path(__file__).resolve().parents[2] / ".indeed_bot.lock"
DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "indeed_apply.log"

CONTINUE_LABELS = (
    "continue",
    "continuer",
    "next",
    "suivant",
    "weiter",
    "siguiente",
    "proceed",
)
SUBMIT_LABELS = (
    "submit",
    "submit application",
    "submit your application",
    "send application",
    "send your application",
    "apply",
    "apply now",
    "apply to this job",
    "déposer ma candidature",
    "soumettre",
    "bewerben",
    "jetzt bewerben",
    "postular",
)
SUBMIT_PREFIXES = (
    "submit",
    "send application",
    "send your application",
    "apply now",
    "apply to this job",
    "déposer ma candidature",
    "soumettre",
    "jetzt bewerben",
    "postular",
)
CONFIRMATION_PHRASES = (
    "application submitted",
    "application has been submitted",
    "application was submitted",
    "thank you for applying",
    "thanks for applying",
    "candidature a été envoyée",
)

LABEL_EXTRACTION_JS = """element => {
    const labels = Array.from(element.labels || [])
        .map(label => label.innerText);
    const parentLabel = element.closest('label');
    const ids = (element.getAttribute('aria-labelledby') || '')
        .split(/\\s+/).filter(Boolean);
    const labelledBy = ids.map(id => {
        const node = document.getElementById(id);
        return node ? node.innerText : '';
    });
    return [
        ...labels,
        ...labelledBy,
        element.getAttribute('aria-label'),
        element.getAttribute('name'),
        element.getAttribute('placeholder'),
        parentLabel ? parentLabel.innerText : ''
    ].filter(Boolean).join(' ');
}"""

CHOICE_LABEL_JS = """element => {
    const labels = Array.from(element.labels || [])
        .map(label => label.innerText);
    const parentLabel = element.closest('label');
    return [
        element.getAttribute('aria-label'),
        element.innerText,
        ...labels,
        parentLabel ? parentLabel.innerText : ''
    ].filter(Boolean).join(' ');
}"""

IS_CHECKED_JS = (
    "element => element.checked === true || "
    "element.getAttribute('aria-checked') === 'true'"
)


@contextmanager
def acquire_single_instance_lock(lock_path=None):
    """Ensure only one Indeed bot instance runs at a time."""
    path = Path(lock_path) if lock_path else DEFAULT_LOCK_PATH
    lock_file = open(path, "a+")
    lock_file.seek(0, os.SEEK_END)
    if lock_file.tell() == 0:
        lock_file.write(" ")
        lock_file.flush()
    lock_file.seek(0)

    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_file.close()
        raise SystemExit(
            "Another instance of the Indeed bot is already running."
        ) from exc

    try:
        yield lock_file
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()


def load_indeed_config(config_path=None):
    """Load Indeed search and browser configuration from YAML."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    camoufox_config = config.get("camoufox") or {}
    search_config = config.get("search") or {}
    base_url = search_config.get("base_url", "")
    site_host = urlparse(base_url).netloc
    if not site_host:
        raise ValueError(f"search.base_url must include a valid Indeed host in {path}")

    raw_user_data_dir = camoufox_config.get("user_data_dir") or ""
    user_data_dir = None
    if raw_user_data_dir:
        candidate = Path(raw_user_data_dir).expanduser()
        if not candidate.is_absolute():
            candidate = (path.parent / candidate).resolve()
        user_data_dir = str(candidate)

    return {
        "config_path": path,
        "base_url": base_url,
        "site_host": site_host,
        "start": int(search_config.get("start", 0) or 0),
        "end": int(search_config.get("end", 100) or 0),
        "language": camoufox_config.get("language", "en"),
        "locale": camoufox_config.get("locale", "en-IN"),
        "user_data_dir": user_data_dir,
    }


def setup_logger(log_path=None):
    return setup_file_logger(
        "indeed_apply", Path(log_path) if log_path else DEFAULT_LOG_PATH
    )


def collect_indeed_apply_links(page, site_host):
    """Collect jobs marked as 'Easily apply' or 'Indeed Apply'."""
    links = []
    job_cards = page.query_selector_all('div[data-testid="slider_item"]')
    for card in job_cards:
        card_text = card.inner_text().casefold()
        if "easily apply" not in card_text and "indeed apply" not in card_text:
            continue

        link = card.query_selector("a.jcs-JobTitle")
        if link:
            job_url = link.get_attribute("href")
            if job_url:
                if job_url.startswith("/"):
                    job_url = f"https://{site_host}{job_url}"
                links.append(job_url)
    return links


def click_and_wait(element, timeout=5):
    if element:
        element.click()
        time.sleep(timeout)


def open_indeed_apply(page, apply_control):
    apply_href = apply_control.get_attribute("href")
    if apply_href:
        apply_url = urljoin(page.url, apply_href)
        hostname = (urlparse(apply_url).hostname or "").lower()
        if hostname != "indeed.com" and not hostname.endswith(".indeed.com"):
            raise ValueError(f"Unexpected Indeed Apply URL host: {hostname}")
        page.goto(apply_url)
        page.wait_for_load_state("domcontentloaded")
    else:
        apply_control.scroll_into_view_if_needed()
        click_and_wait(apply_control, 5)


def find_visible_button(page, labels, prefixes=()):
    normalized_labels = tuple(label.casefold() for label in labels)
    normalized_prefixes = tuple(prefix.casefold() for prefix in prefixes)
    for button in page.query_selector_all(
        'button:visible:not([disabled]):not([aria-disabled="true"]), '
        '[role="button"]:visible:not([aria-disabled="true"]), '
        "a:visible[href]"
    ):
        text = " ".join((button.inner_text() or "").split()).casefold()
        if text in normalized_labels or any(
            text.startswith(f"{prefix} ") for prefix in normalized_prefixes
        ):
            return button
    return None


def is_resume_selected(resume_card):
    return resume_card.evaluate(
        """element => {
            let node = element;
            for (let depth = 0; node && depth < 6; depth++, node = node.parentElement) {
                for (const attribute of ['aria-checked', 'aria-selected', 'data-selected']) {
                    const value = node.getAttribute(attribute);
                    if (value === 'true') return true;
                    if (value === 'false') return false;
                }
                if (node.matches('[role="radio"], input[type="radio"], input[type="checkbox"]')
                    && 'checked' in node) {
                    return node.checked;
                }
                const input = node.querySelector('input[type="radio"], input[type="checkbox"]');
                if (input) return input.checked;
            }
            return null;
        }"""
    )


def has_application_confirmation(page):
    if any(token in page.url.casefold() for token in ("confirmation", "submitted")):
        return True
    body_text = page.locator("body").inner_text(timeout=3000).casefold()
    return any(phrase in body_text for phrase in CONFIRMATION_PHRASES)


def _extract_group_question(group):
    legend = group.locator("legend")
    if legend.count():
        text = " ".join((legend.first.inner_text() or "").split())
        if text:
            return text
    return " ".join((group.inner_text() or "").split())


def _extract_choice_options(locator):
    options = []
    for index in range(locator.count()):
        control = locator.nth(index)
        label = " ".join((control.evaluate(CHOICE_LABEL_JS) or "").split())
        options.append((label, control))
    return options


def _prompt_for_option_answer(question_text, option_labels, question_answerer):
    print(f"Unrecognized Indeed question: {question_text}")
    if option_labels:
        print(f"Available options: {option_labels}")
    answer = input(
        "Enter your accurate answer (saved to this chatbot profile): "
    ).strip()
    if not answer:
        return None
    question_answerer.save_answer(question_text, answer)
    return answer


def _format_answer_text(answer, input_type=""):
    if isinstance(answer, list):
        return ", ".join(resolve_answer_value(str(item), input_type) for item in answer)
    return resolve_answer_value(answer, input_type)


def _round_rejected_experience_fields(page):
    body_text = page.locator("body").inner_text(timeout=3000)
    if not re.search(r"(?:no decimals|whole number|integer only)", body_text, re.I):
        return False

    fields = page.locator(
        'input:visible:not([type="hidden"]), textarea:visible'
    )
    changed = False
    for field_index in range(fields.count()):
        field = fields.nth(field_index)
        label = field.evaluate(LABEL_EXTRACTION_JS) or ""
        if not re.search(r"\bexperience\b", label, re.I):
            continue

        try:
            years = Decimal(field.input_value().strip())
        except InvalidOperation:
            continue
        if not years.is_finite() or years == years.to_integral_value():
            continue

        rounded_years = years.to_integral_value(rounding=ROUND_CEILING)
        field.fill(str(int(rounded_years)))
        changed = True
    return changed


def answer_application_questions(page, question_answerer, interactive=True):
    """Answer Indeed application questions using the shared QuestionAnswerer."""
    unanswered = []
    groups = page.locator(
        'fieldset:visible, [role="radiogroup"]:visible, [role="group"]:visible'
    )
    for group_index in range(groups.count()):
        group = groups.nth(group_index)
        radios = group.get_by_role("radio")
        checkboxes = group.get_by_role("checkbox")
        radio_count = radios.count()
        checkbox_count = checkboxes.count()
        if radio_count == 0 and checkbox_count == 0:
            continue

        group_text = group.inner_text()
        question_text = _extract_group_question(group)
        required = (
            "*" in group_text
            or group.get_attribute("aria-required") == "true"
            or group.locator('input[required], [aria-required="true"]').count() > 0
        )
        selected = group.locator('input:checked, [aria-checked="true"]').count() > 0
        if selected:
            continue

        is_multi = checkbox_count > 0 and radio_count == 0
        choice_options = _extract_choice_options(checkboxes if is_multi else radios)
        option_labels = [label for label, _ in choice_options if label]

        answer = question_answerer.answer_question(
            question_text,
            interactive=False,
            platform="Indeed",
        )
        matched_labels = (
            question_answerer.match_option(
                answer, option_labels, allow_contains=True
            )
            if answer is not None
            else []
        )

        if not matched_labels and required and interactive:
            answer = _prompt_for_option_answer(
                question_text, option_labels, question_answerer
            )
            if answer is not None:
                parsed = (
                    [part.strip() for part in answer.split(",") if part.strip()]
                    if is_multi
                    else answer
                )
                matched_labels = question_answerer.match_option(
                    parsed, option_labels, allow_contains=True
                )

        if not matched_labels:
            if required:
                if answer is not None:
                    unanswered.append(
                        f"{question_text} (answer {answer!r} did not match options)"
                    )
                else:
                    unanswered.append(question_text)
            continue

        if is_multi:
            matched_set = set(matched_labels)
            for label, checkbox in choice_options:
                should_select = label in matched_set
                is_checked = checkbox.evaluate(IS_CHECKED_JS)
                if is_checked != should_select:
                    checkbox.click()
        else:
            target_label = matched_labels[0]
            target_control = next(
                control
                for label, control in choice_options
                if label == target_label
            )
            if not target_control.evaluate(IS_CHECKED_JS):
                target_control.click()

    fields = page.locator(
        'input:visible:not([type="hidden"]), textarea:visible, select:visible'
    )
    for field_index in range(fields.count()):
        field = fields.nth(field_index)
        input_type = (field.get_attribute("type") or "").casefold()
        if input_type in ("radio", "checkbox"):
            continue

        label_text = " ".join((field.evaluate(LABEL_EXTRACTION_JS) or "").split())
        required = (
            field.get_attribute("required") is not None
            or field.get_attribute("aria-required") == "true"
        )
        current_value = field.input_value()
        if current_value:
            continue

        answer = question_answerer.answer_question(
            label_text,
            interactive=(required and interactive),
            platform="Indeed",
        )
        if answer is None:
            if required:
                unanswered.append(label_text or "Unlabeled required field")
            continue

        tag_name = field.evaluate("element => element.tagName.toLowerCase()")
        if tag_name == "select":
            option_labels = field.evaluate(
                "element => Array.from(element.options)"
                ".filter(opt => !opt.disabled && opt.value !== '')"
                ".map(opt => opt.text.trim())"
            )
            matched_labels = question_answerer.match_option(
                answer, option_labels, allow_contains=True
            )
            if not matched_labels:
                if required:
                    unanswered.append(
                        f"{label_text or 'Select field'} "
                        f"(answer {answer!r} did not match options)"
                    )
                continue
            field.select_option(label=matched_labels[0])
        else:
            formatted = _format_answer_text(answer, input_type)
            field.fill(formatted)

    return unanswered


def apply_to_job(context, job_url, logger, question_answerer):
    """Open a new tab, apply to the job, log the result, and close the tab."""
    page = context.new_page()
    in_application_flow = False
    try:
        page.goto(job_url)
        page.wait_for_load_state("domcontentloaded")
        time.sleep(3)
        if page.query_selector('button:visible:text-is("Applied")'):
            logger.info(f"Skipping already-applied job: {job_url}")
            page.close()
            return "skipped"

        apply_btn = None
        for _ in range(20):
            apply_btn = page.query_selector(
                'a:visible[href*="indeedapply"], '
                'button:visible:has(span[class*="css-1ebo7dz"]), '
                'a:visible:has-text("Apply with Indeed"), '
                'button:visible:has-text("Apply with Indeed"), '
                'a:visible:has-text("Postuler avec Indeed"), '
                'button:visible:has-text("Postuler avec Indeed")'
            )
            if apply_btn:
                break
            time.sleep(0.5)
        if apply_btn:
            in_application_flow = True
            open_indeed_apply(page, apply_btn)
        else:
            logger.warning(f"No Indeed Apply button found for {job_url}")
            page.close()
            return False

        start_time = time.time()
        resume_selection_attempted = False
        while True:
            if time.time() - start_time > 40:
                logger.warning(
                    f"Timed out waiting for an application step at {page.url}; "
                    "leaving the page open and stopping the batch."
                )
                return None

            resume_card = page.query_selector(
                '[data-testid="FileResumeCardHeader-title"]'
            )
            if resume_card:
                if not resume_selection_attempted:
                    if is_resume_selected(resume_card) is False:
                        try:
                            resume_card.click()
                        except Exception:
                            parent = resume_card.evaluate_handle(
                                "node => node.parentElement"
                            )
                            if parent:
                                parent.click()
                    resume_selection_attempted = True
                time.sleep(1)
                continuer_btn = find_visible_button(
                    page, CONTINUE_LABELS, prefixes=CONTINUE_LABELS
                )
                if continuer_btn:
                    click_and_wait(continuer_btn, 3)
                    start_time = time.time()
                    continue

            prompt_started = time.time()
            unanswered = answer_application_questions(page, question_answerer)
            start_time += time.time() - prompt_started
            if unanswered:
                logger.warning(
                    f"Unanswered application questions for {job_url}: "
                    f"{'; '.join(unanswered)}"
                )
                return None

            continue_btn = find_visible_button(
                page, CONTINUE_LABELS, prefixes=CONTINUE_LABELS
            )
            if continue_btn:
                click_and_wait(continue_btn, 3)
                if _round_rejected_experience_fields(page):
                    logger.info(
                        "Rounded fractional experience answers after "
                        "whole-number validation."
                    )
                    start_time = time.time()
                    continue
                start_time = time.time()
                continue

            submit_btn = find_visible_button(
                page, SUBMIT_LABELS, prefixes=SUBMIT_PREFIXES
            )
            if submit_btn:
                click_and_wait(submit_btn, 3)
                if has_application_confirmation(page):
                    logger.info(f"Applied successfully to {job_url}")
                elif _round_rejected_experience_fields(page):
                    logger.info(
                        "Rounded fractional experience answers after "
                        "whole-number validation."
                    )
                    start_time = time.time()
                    continue
                else:
                    logger.warning(
                        f"Clicked the submit control but no confirmation was found for {job_url}; "
                        "leaving the page open and stopping the batch."
                    )
                    return None
                break

            time.sleep(1)
        page.close()
        return True
    except Exception as e:
        logger.error(f"Error applying to {job_url}: {e}")
        if in_application_flow:
            return None
        page.close()
        return False


class IndeedBot:
    def __init__(self, username, number=10, config_path=None):
        self.username = username
        self.applno = number
        self.applied_count = 0
        self.config = load_indeed_config(config_path)
        self.site_host = self.config["site_host"]
        self.language = self.config["language"]
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self.owns_context = False
        self.question_answerer = None
        self.logger = setup_logger()

    def init_browser(self):
        (
            self.playwright,
            self.browser,
            self.context,
            self.page,
            self.owns_context,
        ) = connect_to_existing_browser(
            "indeed.com", f"https://{self.site_host}"
        )
        self.question_answerer = QuestionAnswerer(self.username)

    def _has_ppid_cookie(self):
        cookies = self.page.context.cookies()
        return any(cookie.get("name") == "PPID" for cookie in cookies)

    def login(self):
        if not self._has_ppid_cookie():
            print("Token not found, please log in to Indeed first.")
            print("Redirecting to login page...")
            self.page.goto(
                f"https://secure.indeed.com/auth?hl={self.language}",
                wait_until="domcontentloaded",
                timeout=40000,
            )
            input("Press Enter after signing in to Indeed: ")
            if not self._has_ppid_cookie():
                print("Indeed sign-in is still required.")
                return False
        print("Token found, proceeding with job search...")
        return True

    def start_apply(self):
        with acquire_single_instance_lock():
            try:
                self.init_browser()
            except RuntimeError as exc:
                print(exc)
                return {"response": "browser session unavailable", "applied": 0}

            if not self.login():
                return {"response": "login failed", "applied": 0}

            base_url = self.config["base_url"]
            start = self.config["start"]
            end = self.config["end"]
            separator = "&" if "?" in base_url else "?"
            list_urls = [
                f"{base_url}{separator}start={offset}"
                for offset in range(start, end + 1, 10)
            ]

            seen_job_links = set()
            for url in list_urls:
                if self.applied_count >= self.applno:
                    break
                print(f"Visiting URL: {url}")
                self.page.goto(url)
                self.page.wait_for_load_state("domcontentloaded")
                print(
                    "Waiting for page to load, if any cloudflare protection button appears... please click it."
                )
                time.sleep(10)

                try:
                    links = collect_indeed_apply_links(self.page, self.site_host)
                    new_links = [
                        link for link in links if link not in seen_job_links
                    ]
                    seen_job_links.update(new_links)
                    print(
                        f"Found {len(new_links)} new Indeed Apply jobs on this page."
                    )
                except Exception as e:
                    print("Error extracting jobs:", e)
                    new_links = []

                for job_url in new_links:
                    if self.applied_count >= self.applno:
                        break
                    print(f"Applying to: {job_url}")
                    success = apply_to_job(
                        self.context, job_url, self.logger, self.question_answerer
                    )
                    if success is None:
                        input(
                            "Application step needs attention. The page is still open; "
                            "press Enter to stop the bot."
                        )
                        return {
                            "response": "paused for review",
                            "applied": self.applied_count,
                        }
                    if success is True:
                        self.applied_count += 1
                    elif success == "skipped":
                        continue
                    else:
                        self.logger.error(f"Failed to apply to {job_url}")
                    time.sleep(5)
                time.sleep(5)

            print(f"Applied/processed {self.applied_count} Indeed jobs.")
            return {
                "response": "applied successfully",
                "applied": self.applied_count,
            }
