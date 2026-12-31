# NaukriBot

NaukriBot automates job applications on the Naukri platform.
It uses playwright for web automation tasks, and to answer questions while applying for jobs, it uses a Neural network model from tensorflow for classification trained upon user data.

## Workflow Architecture

```mermaid
flowchart TD
    CLI["python -m naukri"]
    CLI --> MODE{"Selected command"}

    MODE -->|--train| TRAIN_PROFILE["Resolve chatbot profile"]
    TRAIN_PROFILE --> PROFILE_DATA["Read naukri/data/user_data.json"]
    TRAIN_PROFILE --> LEARNED_DATA["Read profile learned_questions.json"]
    PROFILE_DATA --> INTENTS["Build profile and skill answer intents"]
    LEARNED_DATA --> INTENTS
    INTENTS --> TRAIN["Train TensorFlow question classifier"]
    TRAIN --> SAVE_MODEL["Save model.keras and training_data.json in profile"]

    MODE -->|--apply| APPLY_SETUP["Choose browser, profile, and job source"]
    APPLY_SETUP --> BROWSER["Open persistent Edge or Chrome profile"]
    BROWSER --> LOGIN["Reuse Naukri session or sign in"]
    LOGIN --> JOBS["Open chosen tab or filtered job search"]
    JOBS --> SELECT["Select jobs and start application"]
    SELECT --> QUESTION{"Application question?"}

    QUESTION -->|Saved answer| ANSWER["Use exact answer from learned_questions.json"]
    QUESTION -->|Skill experience| SKILL["Use configured years, or 0 if unlisted"]
    QUESTION -->|Other known question| MODEL["Classify with saved TensorFlow model"]
    QUESTION -->|Unrecognized| PROMPT["Ask for answer in terminal"]
    PROMPT --> SAVE_ANSWER["Save question and answer to learned_questions.json"]
    SAVE_ANSWER --> ANSWER

    ANSWER --> RESPOND["Select matching option or enter answer"]
    SKILL --> RESPOND
    MODEL --> RESPOND
    RESPOND --> MORE{"More application questions or jobs?"}
    MORE -->|Yes| QUESTION
    MORE -->|No| CLOSE["Finish and close browser session"]
```

# Getting Started

### Prerequisites

- Python
- pip
- venv

### Installation

step 1: Clone the repository

```bash
    git clone https://github.com/aman-dayal/jobautobot.git NaukriBot
```

step 2: Navigate to the folder containing the code

```bash
cd NaukriBot
```

step 3: create a virtual environment and activate it

For linux

```bash
python3 -m venv venv && source venv/bin/activate
```

For Windows powershell

```bash
python -m venv venv &&  venv/scripts/activate.ps1
```

For Windows cmd

```bash
python -m venv venv
call venv/scripts/activate
```

step 4: Install the required packages

```bash
pip install -r requirements.txt
```

step 5: Install the required playwright packages and browser binaries

```bash
playwright install
```

or

```bash
playwright install --with-deps
```

or

```bash
playwright install chromium
```

### Usage

Now that setup is complete, train the model used to answer application questions. Fill in your details in `naukri/data/user_data.json`.
Keep the dob in the format DD/MM/YYYY .
Set `Skills` to a JSON object mapping each technology to years of experience.
The bot answers skill-specific experience questions for technologies outside
that object with `0`.

Finally its time to train the model using the data you just updated.

Make sure you are in the root directory of the project and the virtual environment is activated.

To train the model run:

```bash
python -m naukri --train
```

If there is exactly one existing trained profile, it is selected automatically;
if there are multiple, choose one from the displayed list. If none exists yet,
the model is saved under the default profile.

To apply on Naukri, run:

```bash
python -m naukri --apply
```

When applying, choose `e` for Edge or `c` for Chrome. The bot opens its own
persistent browser profile and navigates to Naukri automatically;
you can keep your regular browser windows open. Sign in to Naukri in the bot's
browser the first time you use it. That profile is saved separately
and reused on later runs. If Naukri asks you to sign in, do so in the browser
and then return to the terminal.
Naukri uses the saved chatbot profile to answer application questions.
If the model cannot recognize a question, the bot asks for your answer in the
terminal and saves the question/answer to the active profile for reuse. Leave
the answer blank to stop that application flow without sending a response.
Saved answers are included the next time you run `python -m naukri --train`.
Application questions can change between job listings, so review and update
`naukri/data/<profile>/learned_questions.json` when a listing introduces new
questions or requires different answers. It contains a JSON list of objects
with `question` and `answer` fields. The bot also adds answers automatically
when you respond to an unrecognized question.
If you would like to apply filters to search for the jobs run:

```bash
python -m naukri --apply --filters
```

Follow the prompts to select the browser and job filters.
The experience filter accepts decimal years and rounds up to the next whole-year option (for example, `2.5` or `2.9` selects `3`).
If Naukri cannot find its apply controls, it leaves the browser open for
inspection until you press Enter in the terminal.
