"""Exercise the desktop controls against real Gymnasium episodes."""

import pygame as pg
import pytest

from game.app import Demo, SIZE, viewport


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg.display.init()
    pg.font.init()
    pg.display.set_mode(SIZE)
    app = Demo()
    yield app
    app.env.close()
    pg.quit()


def test_manual_controls_and_resize(demo):
    canvas = pg.Surface(SIZE)
    demo.draw(canvas)
    demo.click((756, 459))
    demo.draw(canvas)
    demo.click((725, 602))
    assert demo.info["dice"] == 1 and demo.info["moves"] == 1
    demo.key(pg.K_SPACE)
    demo.update(1)
    demo.key(pg.K_2)
    assert demo.info["moves"] == 1
    demo.key(pg.K_r)
    assert demo.info["position"] == 1 and demo.status == "Ready" and demo.total == 0
    assert viewport((550, 500)).size == (550, 370)
    demo.click((996, 78))
    assert demo.env.board.num_squares == 100
    demo.draw(canvas)


@pytest.mark.parametrize("board, optimal", [("small", 3), ("medium", 3), ("large", 7)])
def test_bfs_step_pause_and_win(demo, board, optimal):
    demo.select("board_name", board)
    demo.select("mode", "bfs")
    demo.key(pg.K_n)
    demo.update(1)
    assert demo.info["moves"] == 1
    demo.toggle()
    demo.toggle()
    demo.update(1)
    assert demo.info["moves"] == 1
    demo.toggle()
    for _ in range(optimal):
        demo.update(1)
    assert demo.done and not demo.running and demo.status == "Goal reached"
    assert demo.info["moves"] == optimal
    demo.step()
    assert demo.info["moves"] == optimal


def test_truncation_and_missing_model(demo, monkeypatch):
    demo.select("mode", "random")
    demo.env.max_episode_steps = 1
    demo.step()
    assert demo.done and demo.status == "Episode limit reached"
    monkeypatch.setattr("game.app.discover", lambda *_: {})
    demo.select("mode", "ppo")
    demo.toggle()
    assert not demo.running and "No saved model" in demo.error
