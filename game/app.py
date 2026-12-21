"""Pygame desktop demonstration backed by the original Gymnasium environment."""

from __future__ import annotations

import math

import pygame as pg

from environments.snakes_ladders_env import BOARD_NAMES, SnakesLaddersEnv, load_board
from game.policies import MODES, TRAINED, discover, load_policy

SIZE = (1100, 740)
BG = "#101923"
PANEL = "#1a2836"
CONTROL = "#26394b"
INK = "#f5f6f2"
MUTED = "#b4c5d4"
MINT = "#8ce2bd"
CORAL = "#ff9a8e"
GOLD = "#f5cb79"


class Demo:
    def __init__(self):
        self.boards = {name: load_board(name) for name in BOARD_NAMES}
        self.board_name = "small"
        self.mode = "human"
        self.speed = 1
        self.fonts = {n: pg.font.SysFont("segoeui", n) for n in (15, 17, 19, 24, 34)}
        self.buttons = []
        self.configure()

    def configure(self):
        if hasattr(self, "env"):
            self.env.close()
        self.env = SnakesLaddersEnv(self.boards[self.board_name])
        self.models = discover(self.board_name, self.mode)
        self.seed = next(iter(self.models), None)
        self.policy = None
        self.reset()
        self.board_surface = self.draw_board()

    def reset(self):
        self.obs, self.info = self.env.reset()
        self.reward = self.total = 0
        self.running = self.done = False
        self.status = "Ready"
        self.error = ""
        self.route = [self.info["position"]]
        self.visits = {self.info["position"]: (0, 0.0)}
        self.loop = None
        self.elapsed = self.duration = 0.0

    def load(self):
        if self.mode == "human" or self.policy is not None:
            return True
        try:
            self.policy = load_policy(self.mode, self.env.board, self.models.get(self.seed))
        except Exception as exc:
            self.error = f"Unable to load policy: {exc}"
            return False
        self.error = ""
        return True

    def toggle(self):
        if self.done or not self.load():
            return
        self.running = not self.running
        self.status = "Playing" if self.running else "Paused"

    def step(self, action=None):
        if self.done or self.elapsed < self.duration:
            return
        if action is None:
            if self.mode == "human" or not self.load():
                return
            action = self.policy(int(self.obs))
        previous = self.info["position"]
        self.obs, self.reward, won, truncated, self.info = self.env.step(action)
        self.total += self.reward
        if self.mode in TRAINED and self.loop is None:
            move = self.info["moves"]
            first_move, first_total = self.visits.setdefault(self.info["position"], (move, self.total))
            if first_move != move:
                self.loop = move - first_move, self.total - first_total
        self.route = [previous]
        if self.info["event"] in ("snake", "ladder"):
            self.route.append(previous + self.info["dice"])
        self.route.append(self.info["position"])
        self.elapsed = 0.0
        self.duration = (0.34 if len(self.route) == 3 else 0.24)
        self.done = won or truncated
        if self.done:
            self.running = False
        self.status = "Goal reached" if won else "Episode limit reached" if truncated else (
            "Playing" if self.running else "Paused"
        )

    def update(self, dt):
        self.elapsed += dt * self.speed
        if self.running and self.mode != "human" and self.elapsed >= self.duration:
            self.step()

    def layout(self):
        columns = 6 if self.env.board.num_squares == 30 else 10
        rows = self.env.board.num_squares // columns
        side = 630 // max(columns, rows)
        return 30, 80 + (630 - rows * side) // 2, side, rows, columns

    def center(self, square):
        x, y, side, rows, columns = self.layout()
        row, col = divmod(square - 1, columns)
        col = col if row % 2 == 0 else columns - 1 - col
        return pg.Vector2(x + (col + 0.5) * side, y + (rows - row - 0.5) * side)

    def label(self, surface, value, x, y, size=17, color=INK):
        surface.blit(self.fonts[size].render(str(value), True, color), (x, y))

    def draw_board(self):
        board = self.env.board
        surface = pg.Surface(SIZE, pg.SRCALPHA)
        x, y, side, rows, columns = self.layout()
        pg.draw.rect(surface, PANEL, (x - 6, y - 6, side * columns + 12, side * rows + 12), border_radius=11)
        for square in range(1, board.num_squares + 1):
            center = self.center(square)
            rect = pg.Rect(center.x - side / 2 + 1, center.y - side / 2 + 1, side - 2, side - 2)
            color = "#233547" if (square + (square - 1) // columns) % 2 else "#2c4254"
            if square in (board.start_square, board.goal_square):
                color = "#285f55"
            pg.draw.rect(surface, color, rect, border_radius=5)

        for start, end in board.ladders.items():
            a, b = self.center(start), self.center(end)
            direction = (b - a).normalize()
            across = direction.rotate(90) * 5
            for sign in (-1, 1):
                pg.draw.line(surface, GOLD, a + sign * across, b + sign * across, 3)
            for distance in range(0, int(a.distance_to(b)), 13):
                rung = a + direction * distance
                pg.draw.line(surface, GOLD, rung - across, rung + across, 2)
            pg.draw.circle(surface, GOLD, b, 5)

        for head, tail in board.snakes.items():
            a, b = self.center(head), self.center(tail)
            across = (b - a).normalize().rotate(90) * 10
            points = [a.lerp(b, t / 40) + across * math.sin(t / 40 * 6 * math.pi)
                      for t in range(41)]
            pg.draw.lines(surface, "#783f49", False, points, 9)
            pg.draw.lines(surface, CORAL, False, points, 5)
            pg.draw.circle(surface, CORAL, a, 8)
            pg.draw.circle(surface, BG, a + pg.Vector2(-3, -2), 2)
            pg.draw.circle(surface, BG, a + pg.Vector2(3, -2), 2)

        for square in range(1, board.num_squares + 1):
            center = self.center(square)
            label = self.fonts[15].render(str(square), True, INK)
            origin = (center.x - side / 2 + 6, center.y - side / 2 + 5)
            pg.draw.rect(surface, BG, label.get_rect(topleft=origin).inflate(6, 2), border_radius=4)
            surface.blit(label, origin)
        return surface

    def button(self, surface, label, rect, callback, active=False, disabled=False):
        rect = pg.Rect(rect)
        pg.draw.rect(surface, MINT if active else CONTROL if not disabled else BG, rect, border_radius=7)
        word = self.fonts[17].render(label, True, BG if active else MUTED if disabled else INK)
        surface.blit(word, word.get_rect(center=rect.center))
        if not disabled:
            self.buttons.append((rect, callback))

    def select(self, key, value):
        if getattr(self, key) != value:
            setattr(self, key, value)
            self.configure()

    def change_seed(self, delta):
        seeds = list(self.models)
        if seeds:
            self.seed = seeds[(seeds.index(self.seed) + delta) % len(seeds)]
            self.policy = None
            self.reset()

    def draw(self, surface):
        self.buttons.clear()
        surface.fill(BG)
        self.label(surface, "Smart Dice", 28, 15, 34)
        self.label(surface, "Snakes & Ladders", 232, 33, 17, MUTED)
        pg.draw.circle(surface, CORAL, (486, 46), 4)
        self.label(surface, "Snake", 497, 33, 17, CORAL)
        pg.draw.circle(surface, GOLD, (574, 46), 4)
        self.label(surface, "Ladder", 585, 33, 17, GOLD)
        surface.blit(self.board_surface, (0, 0))
        progress = min(self.elapsed / self.duration, 1.0) if self.duration else 1.0
        segment = min(int(progress * (len(self.route) - 1)), len(self.route) - 1)
        point = self.center(self.route[segment])
        if segment + 1 < len(self.route):
            t = progress * (len(self.route) - 1) - segment
            point = point.lerp(self.center(self.route[segment + 1]), t * t * (3 - 2 * t))
        pg.draw.circle(surface, BG, point, 14)
        pg.draw.circle(surface, MINT, point, 11)
        pg.draw.circle(surface, INK, point, 11, 2)

        pg.draw.rect(surface, PANEL, (682, 22, 394, 695), border_radius=14)
        self.label(surface, "Board", 698, 34, 19)
        for i, name in enumerate(BOARD_NAMES):
            self.button(surface, f"{name.title()} · {30 if i == 0 else 50 if i == 1 else 100}",
                        (698 + 121 * i, 62, 115, 34),
                        lambda name=name: self.select("board_name", name), self.board_name == name)
        self.label(surface, "Player", 698, 107, 19)
        for i, (mode, title) in enumerate(MODES.items()):
            self.button(surface, title, (698 + 91 * (i % 4), 136 + 38 * (i // 4), 86, 33),
                        lambda mode=mode: self.select("mode", mode), mode == self.mode)

        if self.mode in TRAINED:
            self.label(surface, f"Model seed  {self.seed if self.seed is not None else 'N/A'}", 698, 222)
            self.button(surface, "‹", (966, 217, 40, 31), lambda: self.change_seed(-1), disabled=len(self.models) < 2)
            self.button(surface, "›", (1014, 217, 40, 31), lambda: self.change_seed(1), disabled=len(self.models) < 2)

        pg.draw.line(surface, CONTROL, (698, 261), (1059, 261))
        self.label(surface, self.status, 698, 272, 24, CORAL if self.done and self.info["position"] !=
                   self.env.board.goal_square else MINT)
        event = "Invalid" if self.info["invalid"] else self.info["event"].title()
        metrics = (("Square", self.info["position"]), ("Last die", self.info["dice"] or "—"),
                   ("Moves", f"{self.info['moves']} / {self.env.max_episode_steps}"),
                   ("Last reward", f"{self.reward:+g}"), ("Total reward", f"{self.total:+g}"),
                   ("Last event", event if self.info["moves"] else "—"))
        for i, (name, value) in enumerate(metrics):
            x, y = 698 + (i % 3) * 122, 314 + (i // 3) * 54
            self.label(surface, name, x, y, 15, MUTED)
            self.label(surface, value, x, y + 20, 19)

        no_model = self.mode in TRAINED and not self.models
        play = "Pause" if self.running else "Start" if self.status == "Ready" else "Resume"
        self.button(surface, play, (698, 439, 117, 40), self.toggle, active=self.running,
                    disabled=self.done or no_model)
        self.button(surface, "Step", (820, 439, 116, 40), self.step,
                    disabled=self.mode == "human" or self.running or self.done or no_model)
        self.button(surface, "Reset", (941, 439, 116, 40), self.reset)

        self.label(surface, "Speed", 698, 498, 17, MUTED)
        for i, (speed, title) in enumerate(((0.5, "0.5×"), (1, "1×"), (2, "2×"), (4, "4×"))):
            self.button(surface, title, (788 + i * 67, 494, 62, 34),
                        lambda speed=speed: setattr(self, "speed", speed), speed == self.speed)

        if self.mode == "human":
            self.label(surface, "Choose a die value", 698, 549, 19)
            for i in range(6):
                self.button(surface, str(i + 1), (698 + 61 * i, 581, 55, 43),
                            lambda i=i: self.manual(i), disabled=not self.running)
            self.label(surface, "Space · Start / pause    1–6 · Choose die", 698, 662, 15, MUTED)
        else:
            self.label(surface, "Space · Start / pause    N · Step    R · Reset", 698, 662, 15, MUTED)
        if self.loop is not None:
            length, net = self.loop
            self.label(surface, f"Policy loop · {length} moves · {net:+g} reward per loop",
                       698, 620, 17, CORAL if net > 0 else MUTED)
        problem = self.error or ("No saved models found for this board." if no_model else "")
        if problem:
            self.label(surface, problem[:48], 698, 563, 15, CORAL)
            if len(problem) > 48:
                self.label(surface, problem[48:96], 698, 584, 15, CORAL)

    def manual(self, action):
        if self.mode == "human" and self.running:
            self.step(action)

    def click(self, point):
        for rect, callback in self.buttons:
            if rect.collidepoint(point):
                callback()
                return

    def key(self, key):
        if key == pg.K_SPACE:
            self.toggle()
        elif key == pg.K_n and not self.running:
            self.step()
        elif key == pg.K_r:
            self.reset()
        elif pg.K_1 <= key <= pg.K_6:
            self.manual(key - pg.K_1)


def viewport(window_size):
    scale = min(w / base for w, base in zip(window_size, SIZE))
    width, height = (max(1, round(base * scale)) for base in SIZE)
    return pg.Rect((window_size[0] - width) // 2, (window_size[1] - height) // 2, width, height)


def main():
    pg.display.init()
    pg.font.init()
    pg.display.set_caption("Smart Dice · Snakes & Ladders")
    screen = pg.display.set_mode(SIZE, pg.RESIZABLE)
    canvas = pg.Surface(SIZE)
    demo = Demo()
    clock = pg.time.Clock()
    try:
        while True:
            demo.draw(canvas)
            target = viewport(screen.get_size())
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    return
                if event.type == pg.MOUSEBUTTONDOWN and event.button == 1 and target.collidepoint(event.pos):
                    demo.click(((event.pos[0] - target.x) * SIZE[0] / target.width,
                                (event.pos[1] - target.y) * SIZE[1] / target.height))
                    demo.draw(canvas)
                if event.type == pg.KEYDOWN:
                    demo.key(event.key)
                    demo.draw(canvas)
            demo.update(clock.tick(60) / 1000)
            screen.fill(BG)
            screen.blit(pg.transform.smoothscale(canvas, target.size), target)
            pg.display.flip()
    finally:
        demo.env.close()
        pg.quit()
