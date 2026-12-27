# jobautobot

jobautobot is designed to help users find and apply jobs on Naukri platform by automating the whole process.
It uses playwright for web automation tasks, and to answer questions while applying for jobs, it uses a Neural network model from tensorflow for classification trained upon user data.

# Getting Started

### Prerequisites
- Python
- pip
- venv

### Installation

step 1: Clone the repository
```bash
    git clone https://github.com/aman-dayal/jobautobot.git
```
step 2: Navigate to the folder containing the code  
```bash
cd jobautobot
```
step 3: create a virtual environment and activate it

For linux
```bash
python3 -m venv jbvnv && source jbvnv/bin/activate
```
For Windows powershell
```bash
python -m venv jbvnv &&  jbvnv/scripts/activate.ps1
```
For Windows cmd
```bash
python -m venv jbvnv
call jbvnv/scripts/activate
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

Now that setup is complete next step is to train the model that will be used to answer questions while applying for jobs. Navigate to the folder jab/data/user_data.json and fillout the json with your data in the values corresponding to the keys.
Keep the dob in the format DD/MM/YYYY .

Finally its time to train the model using the data you just updated.

Make sure you are in the root directory of the project and the virtual environment is activated.

To train the model run:
```bash
python -m jab --train
```
If there is exactly one existing trained profile, it is selected automatically;
if there are multiple, choose one from the displayed list. If none exists yet,
the model is saved under the default profile.

To apply on Naukri, run:
```bash
python -m jab --apply
```
When applying, choose `e` for Edge or `c` for Chrome. The bot opens its own
persistent browser profile and navigates to Naukri automatically;
you can keep your regular browser windows open. Sign in to Naukri in the bot's
browser the first time you use it. That profile is saved separately
and reused on later runs. If Naukri asks you to sign in, do so in the browser
and then return to the terminal.
Naukri uses the saved chatbot profile to answer application questions.
If you would like to apply filters to search for the jobs run:
```bash
python -m jab --apply --filters
```
Follow the prompts to select the browser and job filters.
The experience filter accepts decimal years and rounds up to the next whole-year option (for example, `2.5` or `2.9` selects `3`).
If Naukri cannot find its apply controls, it leaves the browser open for
inspection until you press Enter in the terminal.

