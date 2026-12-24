import pytest

from blackjack_coach.ui import theme


@pytest.fixture(scope="session", autouse=True)
def themed(qapp):
    theme.apply_theme(qapp)
    return qapp


@pytest.fixture
def shown(qtbot):
    """Show a window, give it the keyboard and wait until both are true."""

    def show(window):
        qtbot.addWidget(window)
        with qtbot.waitExposed(window):
            window.show()
        window.activateWindow()
        qtbot.waitUntil(window.isActiveWindow)
        return window

    return show
