# NaukriBot

NaukriBot automates job applications on **Naukri**, **Indeed**, and **Instahyre** using a shared
**Camoucat** (formerly Camoufox) persistent browser session and a shared question-answering engine.
For Naukri and Indeed application questions, it checks saved answers and profile
facts, then uses a local sentence-embedding model for semantic matching. The
TensorFlow intent classifier remains a high-confidence fallback for simple
questions.

## Workflow Architecture

```mermaid
flowchart TD
    CLI["python -m Jobbot"]
    CLI --> MODE{"Selected command"}

    MODE -->|--train| TRAIN_PROFILE["Resolve chatbot profile"]
    TRAIN_PROFILE --> PROFILE_DATA["Read Jobbot/data/user_data.json"]
    TRAIN_PROFILE --> LEARNED_DATA["Read profile learned_questions.json"]
    PROFILE_DATA --> INTENTS["Build profile and skill answer intents"]
    LEARNED_DATA --> INTENTS
    INTENTS --> TRAIN["Train TensorFlow question classifier"]
    TRAIN --> SAVE_MODEL["Save model.keras and training_data.json in profile"]

    MODE -->|--apply| APPLY_SETUP["Choose platform and profile if needed"]
    APPLY_SETUP --> BROWSER["Open shared persistent Camoucat profile"]
    BROWSER --> PLATFORM{"Platform"}
    PLATFORM -->|naukri| NAUKRI_FLOW["Naukri tabs or filtered search"]
    PLATFORM -->|indeed| INDEED_FLOW["Indeed config.yaml search & Easily Apply"]
    PLATFORM -->|instahyre| INSTAHYRE_FLOW["Instahyre opportunities & one-click Apply"]
    NAUKRI_FLOW --> QUESTION{"Application question?"}
    INDEED_FLOW --> QUESTION
    INSTAHYRE_FLOW --> CLOSE

    QUESTION -->|Saved answer| ANSWER["Use exact answer from learned_questions.json"]
    QUESTION -->|Skill experience| SKILL["Use configured years, or 0 if unlisted"]
    QUESTION -->|Other question| EMBEDDING["Match question to known examples locally"]
    EMBEDDING -->|Confident match| RESPOND
    EMBEDDING -->|Uncertain| SIMPLE{"Single-condition question?"}
    SIMPLE -->|Yes| MODEL["Try high-confidence TensorFlow intent"]
    SIMPLE -->|No| PROMPT["Ask for answer in terminal"]
    MODEL -->|Confident match| RESPOND
    MODEL -->|Uncertain| PROMPT
    PROMPT --> SAVE_ANSWER["Save question and answer to learned_questions.json"]
    SAVE_ANSWER --> ANSWER

    ANSWER --> RESPOND["Select matching option or enter answer"]
    SKILL --> RESPOND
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
python -m nltk.downloader -d venv/nltk_data wordnet punkt_tab
camoucat set official/stable
camoucat fetch
```

The NLTK language data is downloaded separately from the Python package.

`camoucat fetch` downloads the Camoucat browser binary used by Naukri, Indeed, and Instahyre.

### Usage

Now that setup is complete, train the model used to answer application questions. Fill in your details in `Jobbot/data/user_data.json`.
Keep the dob in the format DD/MM/YYYY .
Set `Skills` to a JSON object mapping each technology to years of experience.
The bot answers skill-specific experience questions for technologies outside
that object with `0`. Optionally, use `Skill groups` to map category names to
technology names from `Skills`. The bot answers a category question with the
highest configured experience among the mapped technologies. For example:

```json
{
  "Skill groups": {
    "AI Platform": ["Hugging Face", "Prompt Engineering"],
    "Front End Technologies": ["ReactJS", "React Native", "JavaScript"],
    "Back End Technologies": ["Python", "FastAPI", "PostgreSQL"]
  }
}
```

Customize these mappings in `user_data.json`; users do not need to edit Python
code to add or change categories.
The first application run downloads the sentence-embedding model from Hugging
Face. It runs locally afterward; your profile and questions are not sent to
Hugging Face. An internet connection is needed for the initial download.

Finally its time to train the model using the data you just updated.

Make sure you are in the root directory of the project and the virtual environment is activated.

To train the model run:

```bash
python -m Jobbot --train
```

If there is exactly one existing trained profile, it is selected automatically;
if there are multiple, choose one from the displayed list. If none exists yet,
the model is saved under the default profile.

### Quick Run Commands

From `NaukriBot` with your virtual environment activated:

```bash
# Train the shared model (first time, or after updating user_data.json / learned_questions.json)
python -m Jobbot --train

# Run Naukri (recommended tabs: profile, apply, handpicked, preference, similar_jobs)
python -m Jobbot --apply --platform naukri

# Run Naukri with job search filters
python -m Jobbot --apply --platform naukri --filters

# Run Indeed (edit Jobbot/data/indeed_config.yaml first)
python -m Jobbot --apply --platform indeed

# Run Indeed with a custom config file
python -m Jobbot --apply --platform indeed --config path/to/config.yaml

# Run Instahyre (edit Jobbot/data/instahyre_config.yaml first)
python -m Jobbot --apply --platform instahyre

# Choose platform interactively (n=Naukri, i=Indeed, t=Instahyre)
python -m Jobbot --apply
```

Instahyre uses the opportunities URL in `Jobbot/data/instahyre_config.yaml`.
If Recommended jobs is empty, it searches Search Results using the URL's
`skills` value. It opens each job, clicks an available **Apply** control, and
continues until the requested job limit or no more Apply controls remain. It
does not answer or submit follow-up forms.

To apply on Naukri, run:

```bash
python -m Jobbot --apply --platform naukri
```

To apply on Indeed, edit `Jobbot/data/indeed_config.yaml` (set `search.base_url`, `start`, `end`, and optional browser settings in the existing `camoufox` configuration section), then run:

```bash
python -m Jobbot --apply --platform indeed
```

You can also pass a custom config file with `--config path/to/config.yaml`, or omit `--platform` to choose interactively.

All platforms open the same persistent **Camoucat** browser profile
(`%LOCALAPPDATA%/jobautobot/browser-profiles/camoufox` by default). Sign in to
each site manually in that browser window the first time; cookies and sessions
are saved and reused on later runs.
Naukri and Indeed share the same `Jobbot/data/user_data.json`, trained chatbot profile (`model.keras` / `training_data.json`), and `learned_questions.json`.
For each transformer match, the CLI prints the best and runner-up intents,
their cosine similarity scores, the score margin, configured thresholds, and
whether the match was accepted. These scores are similarities, not probabilities.
If the model cannot recognize a question, the bot asks for your answer in the
terminal and saves the question/answer to the active profile for reuse. Leave
the answer blank to stop that application flow without sending a response.
Saved answers are included the next time you run `python -m Jobbot --train`.
Application questions can change between job listings, so review and update
`Jobbot/data/<profile>/learned_questions.json` when a listing introduces new
questions or requires different answers. It contains a JSON list of objects
with `question` and `answer` fields. The bot also adds answers automatically
when you respond to an unrecognized question.
If you would like to apply filters to search for jobs on Naukri, run:

```bash
python -m Jobbot --apply --platform naukri --filters
```

Follow the prompts to enter your Naukri job filters.
The experience filter accepts decimal years and rounds up to the next whole-year option (for example, `2.5` or `2.9` selects `3`).
If Naukri or Instahyre cannot find job/apply controls, or if Indeed encounters an unrecognized step/unanswered required question, the browser stays open for inspection until you press Enter in the terminal.
Naukri, Indeed, and Instahyre write logs to `naukri_apply.log`,
`indeed_apply.log`, and `instahyre_apply.log`, respectively. Indeed also uses
`.indeed_bot.lock` to prevent concurrent runs.
