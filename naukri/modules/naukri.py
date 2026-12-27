import time
import re
import numpy as np
import nltk 
import json
from urllib.parse import urlparse, urlunparse
from playwright.sync_api import (
    Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError,
    expect,
)
import tensorflow as tf
from nltk.stem import WordNetLemmatizer
from .browser_session import connect_to_existing_browser
from .learned_questions import (
    load_learned_questions,
    normalize_question,
    save_learned_question,
)

APPLICATION_FLOW_TIMEOUT_MS = 15000
MIN_INTENT_CONFIDENCE = 0.75
APPLICATION_SUCCESS_PATTERN = re.compile(
    r"https://.*/myapply/(?:saveApply\?strJobsarr=|historypage(?:[?#]|$))",
    re.IGNORECASE,
)


def _matching_option(answer, options):
    normalized_answer = normalize_question(answer)
    for option in options:
        normalized_option = normalize_question(option)
        if (
            normalized_answer == normalized_option
            or (
                normalized_answer == "skip"
                and normalized_option.startswith("skip ")
            )
            or (
                normalized_option == "skip"
                and normalized_answer.startswith("skip ")
            )
        ):
            return option
    return None

class ChatbotModel():
    def __init__(self, user_data):
        self.lemmatizer = WordNetLemmatizer()
        self.ignore_words = ['?', '!', '.', ',']
        self.user_data = user_data
        self.words = []
        self.classes = []
        self.load_data()
        self.load_model()

    def load_data(self):
        for intent in self.user_data:
            for pattern in intent['patterns']:
                word_list = nltk.word_tokenize(pattern)
                self.words.extend(word_list)
                if intent['tag'] not in self.classes:
                    self.classes.append(intent['tag'])
        self.words = sorted(set([self.lemmatizer.lemmatize(w.lower()) for w in self.words if w not in self.ignore_words]))
        self.classes = sorted(set(self.classes))
    
    def load_model(self):
        model_path = f"./naukri/data/{user}/model.keras"
        self.model = tf.keras.models.load_model(model_path)

    def clean_up_sentence(self, sentence):
        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [self.lemmatizer.lemmatize(word.lower()) for word in sentence_words]
        return sentence_words

    def bow(self, sentence, show_details=True):
        sentence_words = self.clean_up_sentence(sentence)
        bag = [0] * len(self.words)
        for s in sentence_words:
            for i, w in enumerate(self.words):
                if w == s:
                    bag[i] = 1
                    if show_details:
                        print("found in bag: %s" % w)
        return np.array(bag)

    def predict_class(self, sentence):
        p = self.bow(sentence, show_details=False)
        if not np.any(p):
            return []
        res = self.model.predict(np.array([p]))[0]
        ERROR_THRESHOLD = 0.25
        results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
        results.sort(key=lambda x: x[1], reverse=True)
        return_list = []
        for r in results:
            return_list.append({"intent": self.classes[r[0]], "probability": str(r[1])})
        return return_list

    def get_response(self, ints):
        tag = ints[0]['intent']
        for intent in self.user_data:
            if intent['tag'] == tag:
                result = intent['answer']
                break
        res = lambda y: y if y not in " " else "A"
        return res(result)

    def chatbot_response(self, msg):
        intents = self.predict_class(msg)
        if (
            not intents
            or float(intents[0]["probability"]) < MIN_INTENT_CONFIDENCE
        ):
            return None
        return self.get_response(intents)

class ChatbotAgent:
    def __init__(self,page,username):
        global user
        user = username
        self.username = username
        self.page = page
        with open(f"./naukri/data/{user}/training_data.json", 'r') as json_file:
            user_data = json.load(json_file)    
        self.model = ChatbotModel(user_data)
        self.learned_questions = load_learned_questions(username)

    @staticmethod
    def _is_skill_experience_question(question):
        mentions_experience = re.search(
            r"\b(?:experience|years?|working)\b",
            question,
            re.IGNORECASE,
        )
        mentions_skill = re.search(
            r"\b(?:in|with|on)\b",
            question,
            re.IGNORECASE,
        )
        return bool(mentions_experience and mentions_skill)

    def _configured_skill_experience_answer(self, question):
        normalized = normalize_question(question)
        for intent in getattr(self.model, "user_data", []):
            if not str(intent.get("tag", "")).endswith("_exp"):
                continue
            if any(
                normalize_question(pattern) == normalized
                for pattern in intent.get("patterns", [])
            ):
                return intent.get("answer")
        return None

    def _prompt_and_save_answer(self, question, options=None):
        if options:
            print("Available answers:", ", ".join(options))
        print(f"Unrecognized or unverified Naukri question: {question}")
        while True:
            answer = input(
                "Enter your accurate answer (saved to this chatbot profile): "
            ).strip()
            if not answer:
                return None
            if options and _matching_option(answer, options) is None:
                print("Please enter one of the available answers.")
                continue
            self.learned_questions = save_learned_question(
                self.username, question, answer
            )
            print("Saved this question and answer for future applications.")
            return answer

    def answer_question(self, question, options=None):
        normalized = normalize_question(question)
        for item in self.learned_questions:
            if normalize_question(item["question"]) == normalized:
                if not options or _matching_option(item["answer"], options):
                    print("Using a saved answer for this Naukri question.")
                    return item["answer"]

        if self._is_skill_experience_question(question):
            answer = self._configured_skill_experience_answer(question)
            if answer is not None and (
                not options or _matching_option(answer, options)
            ):
                return answer
            return self._prompt_and_save_answer(question, options)

        answer = self.model.chatbot_response(question)
        if answer is not None and (
            not options or _matching_option(answer, options)
        ):
            return answer
        return self._prompt_and_save_answer(question, options)

    def classify_new_question(self):
        page=self.page
        cbcn = page.wait_for_selector(
            ".chatbot_MessageContainer",
            timeout=APPLICATION_FLOW_TIMEOUT_MS,
        )
        time.sleep(2)
        try:
            while cbcn:
                if APPLICATION_SUCCESS_PATTERN.search(page.url):
                    return {"status": "completed"}
                question_element = page.locator(".botMsg").last
                self.page.wait_for_timeout(1000)
                
                question = question_element.inner_text().strip()
                print("New question appeared:", question)
                checkboxes = cbcn.query_selector_all('input[type="checkbox"]')
                radio_buttons = cbcn.query_selector_all('input[type="radio"]')
                text_input = page.locator('.chatbot_MessageContainer .textArea')
                chip = page.query_selector('.chatbot_MessageContainer .chipsContainer .chatbot_Chip')
                suggs = cbcn.query_selector_all('.ssc__heading')
                dob = cbcn.query_selector(".dob__container")
                option_pairs = []
                suggestion_options = []
                if radio_buttons or checkboxes:
                    _buttons = radio_buttons or checkboxes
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
                        option_pairs.append((option_text, option_id))
                    if not option_pairs:
                        raise ValueError("Naukri question options had no selectable IDs.")
                elif suggs:
                    suggestion_options = [
                        el.evaluate('el => el.innerText').strip()
                        for el in suggs
                    ]
                choices = [text for text, _ in option_pairs] or suggestion_options
                if not choices and chip and not text_input.is_visible() and not dob:
                    choices = [chip.inner_text().strip()]

                answer = self.answer_question(question, choices or None)
                if answer is None:
                    print(
                        "No answer entered. The application flow is stopping "
                        "without sending this question."
                    )
                    return {"status": "unanswered"}
                print("answer", answer)

                if radio_buttons or checkboxes:
                    matched = _matching_option(
                        answer,
                        [text for text, _ in option_pairs],
                    )
                    if matched is None:
                        return {
                            "status": "error",
                            "error": "The answer did not match a Naukri option.",
                        }
                    finnas = next(
                        option_id
                        for text, option_id in option_pairs
                        if text == matched
                    )
                    label_ = page.locator(f'label[for="{finnas}"]')
                    label_.click(force=True)
                elif text_input.is_visible():
                    print("The new question requires text input.")
                    text_input.type(answer,delay=100)
                elif suggs:
                    print("found suggs")
                    finnas = _matching_option(answer, suggestion_options)
                    if finnas is None:
                        return {
                            "status": "error",
                            "error": "The answer did not match a Naukri suggestion.",
                        }
                    print(finnas)
                    page.click(f'text="{finnas}"')
                elif dob:
                    date_parts = answer.strip().split("/")
                    if len(date_parts) != 3:
                        return {
                            "status": "error",
                            "error": "The date answer must use DD/MM/YYYY.",
                        }
                    page.locator("input[name='day']").type(date_parts[0],delay=100)
                    page.locator("input[name='month']").type(date_parts[1],delay=100)
                    page.locator("input[name='year']").type(date_parts[2],delay=100)
                elif chip:
                    if not _matching_option(answer, [chip.inner_text().strip()]):
                        return {
                            "status": "error",
                            "error": "The answer did not match the Naukri chat option.",
                        }
                    chip.click()
                    continue
                else:
                    return {
                        "status": "error",
                        "error": "Naukri displayed an unsupported question control.",
                    }
                send = page.locator('.sendMsg')
                try:
                    expect(send).to_be_enabled(timeout=3000)
                    time.sleep(0.5)
                    send.click(timeout=3000)
                except PlaywrightError as exc:
                    return {
                        "status": "error",
                        "error": f"Could not submit the Naukri answer: {exc}",
                    }
                time.sleep(1)
        except PlaywrightTimeoutError as exc:
            if APPLICATION_SUCCESS_PATTERN.search(page.url):
                return {"status": "completed"}
            return {
                "status": "error",
                "error": f"Timed out while processing a Naukri question: {exc}",
            }
        except Exception as e:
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
        self.page_no = 1
        self.tabs = ["profile","apply","preference","similar_jobs"]
        self.pattern = APPLICATION_SUCCESS_PATTERN

    def init_browser(self):
        (
            self.playwright,
            self.browser,
            self.context,
            self.page,
            self.owns_context,
        ) = connect_to_existing_browser("naukri.com", "https://www.naukri.com")
        self.cba = ChatbotAgent(self.page,self.username)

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
            print(f"Error checking the Naukri login session: {e}")
            return False


    def _init_and_login(self):
        try:
            self.init_browser()
        except RuntimeError as exc:
            print(exc)
            return "browser session unavailable"
        if self.login():
            return None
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
                break
            try:
                self.page.wait_for_timeout(2000)
                self.page.goto(jl)
                self.page.wait_for_load_state('networkidle')
                apply = self.page.query_selector('#apply-button')
                apply.click()
                try:
                    expect(self.page.locator(".chatbot_MessageContainer")).to_be_visible(timeout=3000)
                    self.cba.classify_new_question()
                    self.applied_count+=1
                except:
                    try:
                        expect(self.page).to_have_url(self.pattern)
                        self.applied_count+=1
                    except:
                        print(f"✅ Applied to {self.applied_count} jobs.")
                        return
            except Exception as e:
                print(jl,"_______", e)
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
            return
        self.experience = e
        self.location = l
        self.jobage = ja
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
        status = self._init_and_login()
        if status:
            return {"response":status,"applied":0}
        try:
            return self.bot_actions()
        finally:
            self.close()
        
    def bot_actions(self):
        try:
            time.sleep(2)
            if self.tab == "apply":
                print("Opening Naukri recommended jobs.")
                self.page.goto(
                    "https://www.naukri.com/mnjuser/recommendedjobs",
                    timeout=40000,
                )
            else:
                self.page.click('.nI-gNb-menuItems__anchorDropdown')
                if self.tab != "profile":
                    self.page.click(f"#{self.tab}")
            self.page.wait_for_load_state("domcontentloaded")
            if self.applied_count >= self.applno:
                print(f"applied {self.applied_count} jobs")
                return {"response":"applied successfully","applied":self.applied_count}
            else:
                cbapl = self.checkbox_apply()
            if cbapl["status"] == 'failed':
                print(
                    f"{cbapl['error']} Page: {self.page.url}. "
                    "No more jobs were submitted."
                )
                self._pause_for_review()
                return {"response":"apply controls unavailable","applied":self.applied_count}
            elif cbapl["status"] == 'done':
                self.applied_count += cbapl["clicked"]
                self.bot_actions()
            elif cbapl["status"] == 'underway':
                question_result = self.cba.classify_new_question()
                if (
                    question_result
                    and question_result.get("status") == "unanswered"
                ):
                    self._pause_for_review()
                    return {
                        "response": "unanswered application question",
                        "applied": self.applied_count,
                    }
                if (
                    question_result
                    and question_result.get("status") == "error"
                ):
                    print(
                        "Naukri question handling stopped: "
                        f"{question_result['error']}"
                    )
                    self._pause_for_review()
                    return {
                        "response": "application question handling failed",
                        "error": question_result["error"],
                        "applied": self.applied_count,
                    }
                try:
                    expect(self.page).to_have_url(self.pattern)
                    self.applied_count += cbapl["clicked"]
                    self.bot_actions()
                except Exception as e:
                    print("An error occured answering naukri questions :===>",e)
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
