import time
import re
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from playwright.sync_api import (
    Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError,
    expect,
)
from .browser_session import connect_to_existing_browser
from .learned_questions import normalize_question
from .logging_utils import setup_file_logger
from .question_agent import (
    ChatbotModel,
    LEGACY_CLASSIFIER_CONFIDENCE_THRESHOLD,
    MULTI_CONDITION_QUESTION,
    QuestionAnswerer,
    SKILL_EXPERIENCE_ALIASES,
    normalize_skill_groups as _normalize_skill_groups,
)

APPLICATION_FLOW_TIMEOUT_MS = 15000
DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "naukri_apply.log"
APPLICATION_COMPLETION_MESSAGES = {"thank you for your responses"}
RECOMMENDED_JOBS_URL = "https://www.naukri.com/mnjuser/recommendedjobs"
TAB_SELECTORS = {
    "profile": ("#profile", re.compile(r"^Profile\b", re.IGNORECASE)),
    "apply": ("#apply", re.compile(r"^Applies\b", re.IGNORECASE)),
    "handpicked": (
        "#RecoCID_recommended",
        re.compile(r"^Handpicked for you\b", re.IGNORECASE),
    ),
    "preference": ("#preference", re.compile(r"^Preferences\b", re.IGNORECASE)),
    "similar_jobs": ("#similar_jobs", re.compile(r"^Similar\b", re.IGNORECASE)),
}


def setup_naukri_logger(log_path=None):
    return setup_file_logger(
        "naukri_apply", Path(log_path) if log_path else DEFAULT_LOG_PATH
    )


class ChatbotAgent(QuestionAnswerer):
    def __init__(self, page, username, logger=None):
        self.page = page
        self.logger = logger or setup_naukri_logger()
        super().__init__(username)

    def answer_question(self, question):
        return super().answer_question(question, platform="Naukri")

    def classify_new_question(self):
        page=self.page
        cbcn = page.wait_for_selector(
            ".chatbot_MessageContainer",
            timeout=APPLICATION_FLOW_TIMEOUT_MS,
        )
        time.sleep(2)
        try:
            while cbcn:
                question_element = page.locator(".botMsg").last
                self.page.wait_for_timeout(1000)
                
                print("New question appeared:", question_element.inner_text())
                question = question_element.inner_text()
                if normalize_question(question) in APPLICATION_COMPLETION_MESSAGES:
                    print("Naukri confirmed all application responses.")
                    return {"status": "completed"}

                answer = self.answer_question(question)
                if answer is None:
                    print(
                        "No answer entered. The application flow is stopping "
                        "without sending this question."
                    )
                    return {"status": "unanswered"}
                print('answer',answer)
                answer_values = answer if isinstance(answer, list) else [answer]
                if not answer_values or any(
                    not isinstance(value, str) for value in answer_values
                ):
                    raise ValueError(
                        "Naukri question answer must be a string or a list of strings."
                    )
                answer_text = ", ".join(answer_values)

                checkboxes = cbcn.query_selector_all('input[type="checkbox"]')
                radio_buttons = cbcn.query_selector_all('input[type="radio"]')
                text_input = page.locator('.chatbot_MessageContainer .textArea')
                chip = page.query_selector('.chatbot_MessageContainer .chipsContainer .chatbot_Chip')
                suggs = cbcn.query_selector_all('.ssc__heading')
                dob = cbcn.query_selector(".dob__container")
                if chip:
                    print("skipping")
                    chip.click()
                    continue
                elif radio_buttons or checkboxes:
                    _buttons = radio_buttons or checkboxes
                    print("The new question requires a choice selection.")
                    options = []
                    for button in _buttons:
                        option_id = button.get_attribute("id")
                        if not option_id:
                            continue
                        label = page.locator(f'label[for="{option_id}"]')
                        option_text = (
                            label.inner_text().strip()
                            if label.count()
                            else option_id
                        )
                        options.append((option_text, option_id))
                    if not options:
                        raise ValueError("Naukri question options had no selectable IDs.")
                    print("Options:", [text for text, _ in options])
                    matched_options = []
                    for answer_value in answer_values:
                        matched_option = next(
                            (
                                option
                                for option in options
                                if normalize_question(option[0])
                                == normalize_question(answer_value)
                            ),
                            None,
                        )
                        if matched_option and matched_option not in matched_options:
                            matched_options.append(matched_option)
                    if not matched_options:
                        matched_text = self.match_by_sentiment(
                            answer_values[0], [text for text, _ in options]
                        )[0]
                        matched_options = [
                            next(option for option in options if option[0] == matched_text)
                        ]
                    if radio_buttons:
                        matched_options = matched_options[:1]
                    for _, option_id in matched_options:
                        print('FINALANSWER',option_id)
                        page.locator(f'label[for="{option_id}"]').click(force=True)
                elif text_input.is_visible():
                    print("The new question requires text input.")
                    text_input.type(answer_text,delay=100)
                elif suggs:
                    print("found suggs")
                    options = [el.evaluate('el => el.innerText') for el in suggs]
                    finnas = next(
                        (
                            option
                            for answer_value in answer_values
                            for option in options
                            if normalize_question(option)
                            == normalize_question(answer_value)
                        ),
                        None,
                    )
                    if finnas is None:
                        finnas = self.match_by_sentiment(
                            answer_values[0], options
                        )[0]
                    print(finnas)
                    page.click(f'text="{finnas}"')
                elif dob:
                    dob = answer_text.strip().split("/")
                    page.locator("input[name='day']").type(dob[0],delay=100)
                    page.locator("input[name='month']").type(dob[1],delay=100)
                    page.locator("input[name='year']").type(dob[2],delay=100)

                else:
                    return 
                send = page.locator('.sendMsg')
                try:
                    expect(send).to_be_enabled()
                    time.sleep(0.5)
                    send.click(timeout=3000)
                except:
                    return
                time.sleep(1)
        except Exception as e:
            self.logger.exception("Naukri chatbot question flow failed.")
            print(e)
            return {"status": "error", "error": str(e)}

class NaukriBot:
    def __init__(self, username, number=10):
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self.owns_context = False
        self.username = username
        self.applno = number
        self.applied_count = 0
        self.logger = setup_naukri_logger()
        self.page_no = 1
        self.tabs = ["profile", "apply", "handpicked", "preference", "similar_jobs"]
        self.pattern = re.compile(r'https://.*/myapply/saveApply\?strJobsarr=')

    def init_browser(self):
        (
            self.playwright,
            self.browser,
            self.context,
            self.page,
            self.owns_context,
        ) = connect_to_existing_browser("naukri.com", "https://www.naukri.com")
        self.cba = ChatbotAgent(self.page, self.username, logger=self.logger)

    def login(self):
        try:
            if "naukri." not in self.page.url:
                self.page.goto("https://www.naukri.com", timeout=40000)
                self.page.wait_for_load_state("domcontentloaded")

            menu = self.page.locator(".nI-gNb-menuItems__anchorDropdown")
            if menu.count() and menu.first.is_visible():
                print("Using the existing Naukri login session.")
                return True

            login_button = self.page.locator("#login_Layer")
            if login_button.count() and login_button.first.is_visible():
                login_button.first.click()
            elif "/mnjuser/" in self.page.url:
                # The current signed-in Naukri layout no longer always exposes
                # the legacy profile dropdown used by older versions of the site.
                print("Using the existing Naukri login session.")
                return True
            print(
                "Naukri is not signed in. Sign in manually in the browser tab, "
                "then return here."
            )
            input("Press Enter after signing in to Naukri: ")
            if menu.count() and menu.first.is_visible():
                return True
            print("Naukri sign-in is still required.")
            return False
        except PlaywrightError as e:
            self.logger.exception("Error checking the Naukri login session.")
            print(f"Error checking the Naukri login session: {e}")
            return False


    def _init_and_login(self):
        try:
            self.init_browser()
        except RuntimeError as exc:
            self.logger.exception("Could not initialize Naukri browser session.")
            print(exc)
            return "browser session unavailable"
        if self.login():
            self.logger.info("Naukri session is ready.")
            return None
        self.logger.warning("Naukri login failed.")
        self.close()
        return "login failed"
        
    def checkbox_apply(self):
        checkboxes = self.page.get_by_role(
            "checkbox",
            name=re.compile(r"^Select .+ for apply$", re.IGNORECASE),
        )
        checkbox_count = checkboxes.count()
        if checkbox_count == 0:
            checkboxes = self.page.locator(
                'input[type="checkbox"][id^="jobTupleCheck-"], '
                'input[type="checkbox"].tuple-check-input'
            )
            try:
                checkboxes.first.wait_for(
                    state="attached",
                    timeout=APPLICATION_FLOW_TIMEOUT_MS,
                )
            except PlaywrightTimeoutError:
                pass
            checkbox_count = checkboxes.count()
        print(f"Found {checkbox_count} Naukri job checkboxes.")
        if checkbox_count == 0:
            return {"status": "finished", "found": 0, "clicked": 0}

        selected_count = min(checkbox_count, 5)
        for index in range(selected_count):
            checkbox = checkboxes.nth(index)
            if not checkbox.is_checked():
                checkbox.locator("xpath=..").click()

        apply_button = self.page.get_by_role(
            "button",
            name=re.compile(r"^Apply(?:\s+\d+\s+Jobs?)?$", re.IGNORECASE),
        )
        if not apply_button.count():
            return {
                "status": "failed",
                "error": "Naukri Apply button was not found after selecting jobs.",
            }
        if not apply_button.first.is_enabled():
            return {
                "status": "failed",
                "error": "Naukri Apply button remained disabled after selecting jobs.",
            }
        apply_button.first.click()

        try:
            expect(
                self.page.locator(".chatbot_MessageContainer")
            ).to_be_visible(timeout=APPLICATION_FLOW_TIMEOUT_MS)
        except PlaywrightTimeoutError:
            try:
                expect(self.page).to_have_url(self.pattern)
            except PlaywrightTimeoutError:
                return {
                    "status": "failed",
                    "error": "Naukri did not start an application flow after Apply was clicked.",
                }
            return {"status": "done", "clicked": selected_count}

        return {
            "status": "underway",
            "found": checkbox_count,
            "clicked": selected_count,
        }

    def _pause_for_review(self):
        input(
            "Naukri automation stopped. The browser will stay open for review; "
            "press Enter to close it: "
        )
        
    def apply_(self):
        self.page.wait_for_load_state('networkidle')
        job_links = self.page.eval_on_selector_all(
            '.title',
            'elements => elements.map(element => element.getAttribute("href")) .filter(href => href !==null)'
        )
        for jl in job_links:
            if self.applied_count >= self.applno:
                print(f"✅ Applied to {self.applied_count} jobs.")
                self.logger.info(
                    "Reached the Naukri apply limit (%s).", self.applno
                )
                break
            try:
                self.logger.info("Starting Naukri application: %s", jl)
                self.page.wait_for_timeout(2000)
                self.page.goto(jl)
                self.page.wait_for_load_state('networkidle')
                apply = self.page.query_selector('#apply-button')
                apply.click()
                try:
                    expect(self.page.locator(".chatbot_MessageContainer")).to_be_visible(timeout=3000)
                    self.cba.classify_new_question()
                    self.applied_count+=1
                    self.logger.info(
                        "Counted Naukri application %s; total=%s.",
                        jl,
                        self.applied_count,
                    )
                except:
                    try:
                        expect(self.page).to_have_url(self.pattern)
                        self.applied_count+=1
                        self.logger.info(
                            "Naukri submitted application %s; total=%s.",
                            jl,
                            self.applied_count,
                        )
                    except:
                        print(f"✅ Applied to {self.applied_count} jobs.")
                        self.logger.warning(
                            "Naukri application did not complete: %s", jl
                        )
                        return
            except Exception as e:
                print(jl,"_______", e)
                self.logger.exception("Naukri application failed: %s", jl)
                continue 
        if self.applied_count<self.applno:
            self.page_no+=1
            parsed = urlparse(self.base_page_url)
            new_path = parsed.path + f"-{self.page_no}"
            modified_url = urlunparse(parsed._replace(path=new_path))
            try:
                self.page.goto(modified_url)
            except:
                print(f"✅ Applied to {self.applied_count} jobs.")
                return
            print(f'goin to page {self.page_no}')
            self.apply_()

    def filter_apply(self,s,e='',l='',ja='3'):
        self.search = s
        if not self.search:
            print("Search keyword required")
            self.logger.warning("Naukri filtered apply requires a search keyword.")
            return
        self.experience = e
        self.location = l
        self.jobage = ja
        self.logger.info("Starting Naukri filtered apply with limit %s.", self.applno)
        status = self._init_and_login()
        if status:
            return {"response":status,"applied":0}
        try:
            time.sleep(1)
            self.filter_()
            self.base_page_url = self.page.url
            self.apply_()
            return {"response":"applied successfully","applied":self.applied_count}
        finally:
            self.close()

    def filter_(self):
        serch = self.page.locator(".nI-gNb-sb__icon-wrapper")
        serch.click() 
        self.page.locator('input[placeholder="Enter keyword / designation / companies"]').type(self.search,delay=100)
        if self.location:
            self.page.locator('input[placeholder="Enter location"]').type(self.location,delay=100)
        if self.experience:
            self.page.locator('#experienceDD').click()
            self.page.locator(f'li[index="{self.experience}"]').click()
        serch.click()
        self.page.wait_for_load_state('load')
        curl = self.page.url 
        if self.jobage:
            nurl = curl+f"&jobAge={self.jobage}"
            self.page.goto(nurl)

    def start_apply(self,tab):
        self.tabIndex = 0
        self.tab = tab
        self.logger.info(
            "Starting Naukri apply on tab %s with limit %s.",
            self.tab,
            self.applno,
        )
        status = self._init_and_login()
        if status:
            return {"response":status,"applied":0}
        try:
            return self.bot_actions()
        finally:
            self.close()
        
    def _open_recommended_tab(self):
        if "/mnjuser/recommendedjobs" not in self.page.url:
            print(f"Opening Naukri recommended jobs ({self.tab}).")
            self.page.goto(RECOMMENDED_JOBS_URL, timeout=40000)
            self.page.wait_for_load_state("domcontentloaded")

        selector, tab_pattern = TAB_SELECTORS.get(
            self.tab, (f"#{self.tab}", None)
        )
        tab_locator = self.page.locator(selector)
        try:
            tab_locator.first.wait_for(
                state="visible", timeout=APPLICATION_FLOW_TIMEOUT_MS
            )
        except PlaywrightTimeoutError:
            if tab_pattern is not None:
                tab_locator = self.page.get_by_role("tab", name=tab_pattern)

        if not tab_locator.count():
            dropdown = self.page.locator(".nI-gNb-menuItems__anchorDropdown")
            if dropdown.count() and dropdown.first.is_visible():
                dropdown.first.click()
                tab_locator = self.page.locator(selector)

        if not tab_locator.count():
            raise ValueError(
                f"Naukri tab '{self.tab}' was not found on {self.page.url}."
            )

        tab_locator.first.wait_for(
            state="visible", timeout=APPLICATION_FLOW_TIMEOUT_MS
        )
        tab_button = tab_locator.first.locator('button[role="tab"]')
        target = tab_button.first if tab_button.count() else tab_locator.first
        if target.get_attribute("aria-selected") != "true":
            target.click()
            if target.get_attribute("role") == "tab":
                try:
                    expect(target).to_have_attribute(
                        "aria-selected",
                        "true",
                        timeout=APPLICATION_FLOW_TIMEOUT_MS,
                    )
                except AssertionError:
                    pass
            self.page.wait_for_timeout(1000)

    def bot_actions(self):
        try:
            time.sleep(2)
            self._open_recommended_tab()
            self.page.wait_for_load_state("domcontentloaded")
            if self.applied_count >= self.applno:
                print(f"applied {self.applied_count} jobs")
                self.logger.info(
                    "Reached the Naukri apply limit (%s).", self.applno
                )
                return {"response":"applied successfully","applied":self.applied_count}
            else:
                cbapl = self.checkbox_apply()
            if cbapl["status"] == 'failed':
                self.logger.error(
                    "Naukri apply controls unavailable at %s: %s",
                    self.page.url,
                    cbapl["error"],
                )
                print(
                    f"{cbapl['error']} Page: {self.page.url}. "
                    "No more jobs were submitted."
                )
                self._pause_for_review()
                return {"response":"apply controls unavailable","applied":self.applied_count}
            elif cbapl["status"] == 'done':
                self.applied_count += cbapl["clicked"]
                self.logger.info(
                    "Naukri bulk apply submitted %s jobs; total=%s.",
                    cbapl["clicked"],
                    self.applied_count,
                )
                self.bot_actions()
            elif cbapl["status"] == 'underway':
                question_result = self.cba.classify_new_question()
                self.logger.info(
                    "Naukri question flow result for %s: %s",
                    self.page.url,
                    question_result.get("status", "completed")
                    if question_result
                    else "unknown",
                )
                if (
                    question_result
                    and question_result.get("status") == "unanswered"
                ):
                    self._pause_for_review()
                    return {
                        "response": "unanswered application question",
                        "applied": self.applied_count,
                    }
                if question_result and question_result.get("status") == "error":
                    raise RuntimeError(question_result["error"])
                try:
                    expect(self.page).to_have_url(self.pattern)
                    self.applied_count += cbapl["clicked"]
                    self.logger.info(
                        "Naukri submitted %s jobs; total=%s.",
                        cbapl["clicked"],
                        self.applied_count,
                    )
                    self.bot_actions()
                except Exception as e:
                    print("An error occured answering naukri questions :===>",e)
                    self.logger.exception(
                        "Naukri application submission failed at %s.",
                        self.page.url,
                    )
                    self.close()
                    return {"response":"error on botactions","error":str(e)}
            elif cbapl['status']=="finished":
                print(
                    "No Naukri bulk-apply checkboxes were found on "
                    f"{self.page.url}. No jobs were submitted."
                )
                self._pause_for_review()
                return {"response":"no apply checkboxes found","applied":self.applied_count}
        except Exception as e:
            self.close()
            print(f"applied {self.applied_count} jobs but an error occured :===>{str(e)}")
            self.logger.exception(
                "Naukri bot failed after counting %s applications.",
                self.applied_count,
            )
            self._pause_for_review()
            return {
                "response": "error on botactions",
                "error": str(e),
                "applied": self.applied_count,
            }
        
    def close(self):
        if self.owns_context:
            try:
                if self.context:
                    self.context.close()
            finally:
                if self.playwright:
                    self.playwright.stop()
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self.owns_context = False
