import unittest
from unittest import mock

from Jobbot.modules import instahyre


class _FakeLocator:
    def __init__(self, items):
        self.items = items

    def count(self):
        return len(self.items)

    def nth(self, index):
        return self.items[index]


class _FakeJob:
    def __init__(self, name, can_apply=True, external_apply=False):
        self.name = name
        self.can_apply = can_apply
        self.external_apply = external_apply
        self.applied = False


class _FakeViewButton:
    def __init__(self, page, job):
        self.page = page
        self.job = job

    def is_visible(self):
        return True

    def evaluate(self, script):
        return self.job.name

    def click(self):
        self.page.selected_job = self.job


class _FakeApplyButton:
    def __init__(self, job):
        self.job = job

    def is_visible(self):
        return True

    def is_enabled(self):
        return True

    def evaluate(self, script):
        if script is instahyre.EXTERNAL_APPLY_JS:
            return self.job.external_apply
        raise AssertionError("Unexpected apply-control evaluation")

    def click(self):
        self.job.applied = True


class _FakeCloseButton:
    def __init__(self, page):
        self.page = page

    def is_visible(self):
        return True

    def click(self):
        self.page.modal_closed = True


class _FakeSearchTab:
    def __init__(self, page):
        self.page = page

    def is_visible(self):
        return True

    def click(self):
        self.page.search_results_selected = True


class _FakeSearchInput:
    def __init__(self, page):
        self.page = page

    def is_visible(self):
        return True

    def fill(self, value):
        self.page.search_term = value


class _FakeSearchButton:
    def __init__(self, page):
        self.page = page

    def is_visible(self):
        return True

    def click(self):
        self.page.search_submitted = True


class _FakePage:
    def __init__(self, jobs, text_controls=False, search_controls=False):
        self.jobs = jobs
        self.selected_job = None
        self.text_controls = text_controls
        self.search_controls = search_controls
        self.search_results_selected = False
        self.search_term = ""
        self.search_submitted = False
        self.modal_closed = False

    def get_by_role(self, role, name):
        if (
            self.search_controls
            and role == "button"
            and name is instahyre.SEARCH_BUTTON_NAME
        ):
            return _FakeLocator([_FakeSearchButton(self)])
        if self.text_controls:
            return _FakeLocator([])
        if self.search_controls and role in ("button", "link"):
            return _FakeLocator([])
        if self.search_controls and role == "tab":
            if name is instahyre.SEARCH_RESULTS_NAME:
                return _FakeLocator([_FakeSearchTab(self)])
        if role == "button" and name is instahyre.VIEW_JOB_NAME:
            return _FakeLocator(
                [_FakeViewButton(self, job) for job in self.jobs]
            )
        if role == "button" and name is instahyre.APPLY_NAME:
            if (
                self.selected_job
                and self.selected_job.can_apply
                and not self.selected_job.applied
            ):
                return _FakeLocator([_FakeApplyButton(self.selected_job)])
        return _FakeLocator([])

    def get_by_text(self, name):
        if self.text_controls and name is instahyre.SEARCH_RESULTS_NAME:
            return _FakeLocator([])
        if self.search_controls and name is instahyre.SEARCH_RESULTS_NAME:
            return _FakeLocator([_FakeSearchTab(self)])
        if self.search_controls and name is instahyre.SEARCH_BUTTON_NAME:
            return _FakeLocator([_FakeSearchButton(self)])
        if name is instahyre.VIEW_JOB_NAME:
            return _FakeLocator(
                [_FakeViewButton(self, job) for job in self.jobs]
            )
        if (
            name is instahyre.APPLY_NAME
            and self.selected_job
            and self.selected_job.can_apply
            and not self.selected_job.applied
        ):
            return _FakeLocator([_FakeApplyButton(self.selected_job)])
        return _FakeLocator([])

    def locator(self, _selector):
        if "close" in _selector and self.selected_job:
            return _FakeLocator([_FakeCloseButton(self)])
        if self.search_controls and _selector == "text=Search Results":
            return _FakeLocator([_FakeSearchTab(self)])
        if self.search_controls:
            return _FakeLocator([_FakeSearchInput(self)])
        return _FakeLocator([])

    def wait_for_timeout(self, _milliseconds):
        pass


class InstahyreTests(unittest.TestCase):
    def _bot(self, jobs, limit):
        bot = object.__new__(instahyre.InstahyreBot)
        bot.applno = limit
        bot.applied_count = 0
        bot.page = _FakePage(jobs)
        bot.logger = mock.Mock()
        return bot

    def test_default_config_uses_instahyre_opportunities_url(self):
        config = instahyre.load_instahyre_config()

        self.assertEqual(
            config["base_url"],
            "https://www.instahyre.com/candidate/opportunities/"
            "?company_size=0&job_type=0&search=true&skills=full+stack",
        )
        self.assertEqual(config["search_term"], "full stack")

    def test_applies_available_jobs_until_cli_limit(self):
        jobs = [
            _FakeJob("Company A"),
            _FakeJob("Company B", can_apply=False),
            _FakeJob("Company C"),
            _FakeJob("Company D"),
        ]
        bot = self._bot(jobs, limit=2)

        bot._apply_available_jobs()

        self.assertEqual(bot.applied_count, 2)
        self.assertEqual(
            [job.name for job in jobs if job.applied],
            ["Company A", "Company C"],
        )

    def test_stops_when_no_job_has_an_apply_control(self):
        jobs = [_FakeJob("Company A", can_apply=False), _FakeJob("Company B", can_apply=False)]
        bot = self._bot(jobs, limit=10)

        bot._apply_available_jobs()

        self.assertEqual(bot.applied_count, 0)
        self.assertFalse(any(job.applied for job in jobs))

    def test_skips_external_apply_and_continues_to_the_next_job(self):
        jobs = [
            _FakeJob("Company A", external_apply=True),
            _FakeJob("Company B"),
        ]
        bot = self._bot(jobs, limit=1)

        bot._apply_available_jobs()

        self.assertEqual(bot.applied_count, 1)
        self.assertFalse(jobs[0].applied)
        self.assertTrue(jobs[1].applied)
        self.assertTrue(bot.page.modal_closed)

    def test_falls_back_to_text_controls_without_accessible_roles(self):
        bot = self._bot([_FakeJob("Company A")], limit=1)
        bot.page = _FakePage([_FakeJob("Company A")], text_controls=True)
        bot._apply_available_jobs()

        self.assertEqual(bot.applied_count, 1)

    def test_searches_configured_term_in_search_results(self):
        bot = self._bot([], limit=1)
        bot.config = instahyre.load_instahyre_config()
        bot.page = _FakePage([], text_controls=True, search_controls=True)

        self.assertTrue(bot._open_search_results())
        self.assertTrue(bot.page.search_results_selected)
        self.assertEqual(bot.page.search_term, "full stack")
        self.assertTrue(bot.page.search_submitted)

    def test_falls_back_to_search_results_when_recommendations_are_empty(self):
        bot = self._bot([], limit=1)
        bot.config = instahyre.load_instahyre_config()
        bot._looks_signed_out = mock.Mock(return_value=False)
        job = _FakeJob("Company A")

        def open_search_results():
            bot.page.jobs = [job]
            return True

        bot._open_search_results = mock.Mock(side_effect=open_search_results)
        bot._apply_available_jobs()

        self.assertEqual(bot._open_search_results.call_count, 1)
        self.assertEqual(bot.applied_count, 1)
        self.assertTrue(job.applied)

    def test_keeps_browser_open_for_inspection_when_no_jobs_are_applied(self):
        bot = self._bot([], limit=10)
        bot.config = {"base_url": "https://www.instahyre.com/candidate/opportunities/"}
        page = mock.Mock(url=bot.config["base_url"])

        with (
            mock.patch.object(
                instahyre,
                "connect_to_existing_browser",
                return_value=(None, None, None, page, None),
            ),
            mock.patch.object(bot, "_apply_available_jobs"),
            mock.patch("builtins.input", return_value="") as input_prompt,
        ):
            result = bot.start_apply()

        self.assertEqual(result, {"response": "no applicable jobs", "applied": 0})
        input_prompt.assert_called_once_with(
            "Instahyre browser is still open for inspection. Press Enter to close it: "
        )


if __name__ == "__main__":
    unittest.main()
