import argparse
import json
import math
from pathlib import Path
from .modules.naukri import NaukriBot
from .modules.model import ChatbotBuild
from .modules.browser_session import configure_browser, close_browser_session


PLATFORM_ALIASES = {
    "n": "naukri",
    "naukri": "naukri",
    "i": "indeed",
    "indeed": "indeed",
    "t": "instahyre",
    "instahyre": "instahyre",
}


def resolve_profile(profile, require_trained=False):
    data_dir = Path(__file__).resolve().parent / "data"
    if profile:
        return profile

    profiles = sorted(
        folder.name
        for folder in data_dir.iterdir()
        if folder.is_dir()
        and (folder / "training_data.json").is_file()
        and (folder / "model.keras").is_file()
    )
    if len(profiles) == 1:
        return profiles[0]
    if len(profiles) > 1:
        print("Choose a saved chatbot profile:")
        for index, name in enumerate(profiles, start=1):
            print(f"{index}. {name}")
        choice = input("Profile number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(profiles):
            return profiles[int(choice) - 1]
        raise ValueError("Invalid chatbot profile selection.")
    if require_trained:
        raise ValueError(
            "No trained chatbot profile found. Run `python -m Jobbot --train` first."
        )
    return "default"


def resolve_platform(platform):
    if platform:
        return PLATFORM_ALIASES[platform.lower()]
    choice = input(
        "Choose platform (n=Naukri, i=Indeed, t=Instahyre): "
    ).strip().lower()
    resolved = PLATFORM_ALIASES.get(choice)
    if not resolved:
        raise ValueError(
            "Invalid platform. Choose 'n' for Naukri, 'i' for Indeed, "
            "or 't' for Instahyre."
        )
    return resolved


def apply_naukri(profile, number, filters):
    bot = NaukriBot(profile, number)
    if filters:
        print("Choose your Naukri filters to apply::::")
        search = input("Job search criteria or keyword to search for (required if applying filters): ")
        experience = input("Years of experience (optional; decimals round up, leave blank if none): ")
        location = input("Job location (optional, leave blank if none): ")
        job_age = input("Age of job posting in days (default set to 3 days): ")
        experience = math.ceil(float(experience)) if experience else None
        job_age = int(job_age) if job_age else None
        return bot.filter_apply(search, experience, location, job_age)

    tab_aliases = {
        "p": "profile",
        "a": "apply",
        "h": "handpicked",
        "handpicked for you": "handpicked",
        "handpicked_for_you": "handpicked",
        "pr": "preference",
        "s": "similar_jobs",
    }
    tab_options = [
        "profile (p)",
        "apply (a)",
        "handpicked (h)",
        "preference (pr)",
        "similar_jobs (s)",
    ]
    tab = input(f"Choose from these options to start: {tab_options} : ").strip().lower()
    tab = tab_aliases.get(tab, tab)
    if tab not in bot.tabs:
        print(f"Invalid option '{tab}'. Choose from: {tab_options}")
        return None
    return bot.start_apply(tab)


def apply_indeed(profile, number, config_path=None):
    from .modules.indeed import IndeedBot, load_indeed_config

    config = load_indeed_config(config_path)
    configure_browser(
        "camoucat",
        user_data_dir=config["user_data_dir"],
        locale=config["locale"],
    )
    bot = IndeedBot(profile, number, config_path=config_path)
    return bot.start_apply()


def apply_instahyre(number, config_path=None):
    from .modules.instahyre import InstahyreBot, load_instahyre_config

    bot = InstahyreBot(number, config_path=config_path)
    configure_browser(
        "camoucat",
        user_data_dir=bot.config["user_data_dir"],
        locale=bot.config["locale"],
    )
    return bot.start_apply()


def main():
    parser = argparse.ArgumentParser(
        description="Apply using Naukri, Indeed, or Instahyre with Camoucat"
    )
    parser.add_argument("--apply", action="store_true", help="To start applying")
    parser.add_argument("--train", action="store_true", help="To train the model")
    parser.add_argument(
        "--profile",
        "--email",
        dest="profile",
        help="optional saved chatbot profile folder name; not used for browser login",
    )
    parser.add_argument("--filters", action="store_true", help="boolean weather to apply filters or not")
    parser.add_argument(
        "--platform",
        choices=["naukri", "indeed", "instahyre"],
        help="job platform to use (naukri, indeed, or instahyre)",
    )
    parser.add_argument(
        "--config",
        help="optional path to Indeed or Instahyre YAML configuration file",
    )
    args = parser.parse_args()
    if args.apply:
        try:
            platform = resolve_platform(args.platform)
        except ValueError as exc:
            print(exc)
            return

        filt = args.filters
        if platform == "naukri":
            print("filters", filt)
            configure_browser("camoucat")

        number = int(input("Number of jobs to apply (default=10): ") or 10)

        try:
            try:
                if platform == "instahyre":
                    apply_instahyre(number, config_path=args.config)
                    return
                username = resolve_profile(args.profile, require_trained=True)
            except ValueError as exc:
                print(exc)
            else:
                if platform == "indeed":
                    apply_indeed(username, number, config_path=args.config)
                else:
                    apply_naukri(username, number, filt)
        finally:
            close_browser_session()
    elif args.train:
        try:
            username = resolve_profile(args.profile)
        except ValueError as exc:
            print(exc)
            return
        chb = ChatbotBuild(username)
        chb.train_model()
        training_data = chb.training_data
        training_data_path = Path(__file__).resolve().parent / "data" / username / "training_data.json"
        training_data_path.write_text(json.dumps(training_data, indent=4), encoding="utf-8")
    else:
        print("Use --apply to start applying or --train to train the model")


if __name__ == "__main__":
    main()
