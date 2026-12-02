from collections import deque
from os import environ
from pathlib import Path

import numpy as np

from .predator_prey import Simulation
from .prey_signals import CUE_LABELS, CUE_RESULTS, MOVEMENT_CUES

environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame


BACKGROUND = (16, 24, 31)
PANEL = (26, 36, 43)
LINE = (60, 77, 82)
INK = (237, 242, 237)
MUTED = (173, 188, 183)
PREY = (115, 226, 203)
PREDATOR = (255, 159, 108)
BARE = (37, 48, 51)
GRASS = (61, 89, 71)
HISTORY = 120


class Viewer:
    def __init__(self, config, *, comparison_directory=None):
        self.config = config
        self.size = (1120, 660)
        self.canvas = pygame.Surface(self.size)
        self.title = pygame.font.SysFont("segoeui", 24, bold=True)
        self.heading = pygame.font.SysFont("segoeui", 19, bold=True)
        self.body = pygame.font.SysFont("segoeui", 16)
        self.small = pygame.font.SysFont("segoeui", 14)
        self.buttons = {}
        self.phase_path = (comparison_directory or Path(CUE_RESULTS)) / "phase_portraits.png"
        self.phase_image = None
        self.show_phase = False
        self.reset()

    def reset(self):
        self.playing = False
        self.worlds = [Simulation(self.config, cue) for cue in MOVEMENT_CUES]
        self.history = [deque([world.sample], maxlen=HISTORY + 1) for world in self.worlds]

    def step(self):
        for world, history in zip(self.worlds, self.history):
            history.append(world.step())

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            action = {pygame.K_SPACE: "play", pygame.K_RIGHT: "step", pygame.K_r: "reset",
                      pygame.K_ESCAPE: "simulation", pygame.K_p: "phase"}.get(event.key)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            action = next((name for name, rect in self.buttons.items() if rect.collidepoint(event.pos)), None)
        else:
            return
        if action == "phase" and self.phase_path.is_file():
            self.playing = False
            self.show_phase = True
        elif action == "simulation":
            self.show_phase = False
        elif self.show_phase:
            return
        elif action == "play":
            self.playing = not self.playing
        elif action == "step":
            self.playing = False
            self.step()
        elif action == "reset":
            self.reset()

    def text(self, value, font, xy, color=INK):
        self.canvas.blit(font.render(str(value), True, color), xy)

    def button(self, action, label, rect, selected=False):
        self.buttons[action] = rect
        pygame.draw.rect(self.canvas, PANEL, rect, border_radius=5)
        pygame.draw.rect(self.canvas, PREY if selected else LINE, rect, 2 if selected else 1, border_radius=5)
        word = self.body.render(label, True, INK)
        self.canvas.blit(word, word.get_rect(center=rect.center))

    def draw_figure(self):
        if self.phase_image is None:
            image = pygame.image.load(str(self.phase_path))
            box = image.get_rect().fit(pygame.Rect(0, 50, self.size[0], self.size[1] - 50))
            self.phase_image = pygame.transform.smoothscale(image, box.size), box
        self.canvas.blit(*self.phase_image)
        self.button("simulation", "Back to simulation", pygame.Rect(14, 8, 155, 32))

    def draw_map(self, world, box):
        size = world.config.size
        ripe = world.grass_ready.reshape(size, size) <= world.tick
        colors = np.where(ripe[..., None], GRASS, BARE).astype(np.uint8)
        terrain = pygame.surfarray.make_surface(colors.swapaxes(0, 1))
        self.canvas.blit(pygame.transform.scale(terrain, box.size), box)
        cell = box.width / size
        prey = np.bincount(world.positions[~world.predator], minlength=size ** 2)
        predators = np.bincount(world.positions[world.predator], minlength=size ** 2)
        for site in np.flatnonzero(prey + predators):
            row, col = divmod(int(site), size)
            x = box.x + round((col + 0.5) * cell)
            y = box.y + round((row + 0.5) * cell)
            shared = prey[site] > 0 and predators[site] > 0
            offset = round(0.24 * cell) if shared else 0
            limit = 0.22 if shared else 0.45
            if prey[site]:
                radius = max(1, round(cell * min(limit, 0.18 * np.sqrt(prey[site]))))
                pygame.draw.circle(self.canvas, PREY, (x - offset, y), radius)
            if predators[site]:
                radius = max(1, round(cell * min(limit, 0.23 * np.sqrt(predators[site]))))
                center = x + offset
                pygame.draw.polygon(self.canvas, PREDATOR, [
                    (center, y - radius), (center - radius, y + radius), (center + radius, y + radius)])
        self.draw_trails(world, box, cell)

    def draw_trails(self, world, box, cell):
        size = world.config.size

        def point(site):
            return pygame.Vector2(box.x + (site % size + 0.5) * cell, box.y + (site // size + 0.5) * cell)

        self.canvas.set_clip(box)
        for edges in world.signals.trails:
            for root, sender, observer, destination in edges:
                color = (255, 218, 104) if root >= 0 else MUTED
                for start, end in ((sender, observer), (observer, destination)):
                    a, b = point(start), point(end)
                    delta = pygame.Vector2(*((v + box.width / 2) % box.width - box.width / 2 for v in b - a))
                    pygame.draw.line(self.canvas, color, a, a + delta, 2)
                    pygame.draw.line(self.canvas, color, b - delta, b, 2)
                if root >= 0:
                    pygame.draw.circle(self.canvas, color, point(root), max(3, round(cell * 0.47)), 2)
        self.canvas.set_clip(None)

    def draw_history(self, samples, box, ceiling):
        points = list(samples)
        first = max(0, points[-1].tick - HISTORY)
        for fraction in (0, 0.5, 1):
            y = box.bottom - round(fraction * box.height)
            pygame.draw.line(self.canvas, LINE, (box.left, y), (box.right, y))
        self.text(ceiling, self.small, (box.left, box.top - 20), MUTED)
        self.text(0, self.small, (box.left - 13, box.bottom - 10), MUTED)
        for field, color in (("prey", PREY), ("predators", PREDATOR)):
            line = [(box.left + round((s.tick - first) / HISTORY * box.width),
                     box.bottom - round(getattr(s, field) / ceiling * box.height)) for s in points]
            if len(line) > 1:
                pygame.draw.lines(self.canvas, color, False, line, 2)
            pygame.draw.circle(self.canvas, color, line[-1], 3)
        self.text(first, self.small, (box.left, box.bottom + 5), MUTED)
        self.text("tick", self.small, (box.centerx - 10, box.bottom + 5), MUTED)
        end = self.small.render(str(first + HISTORY), True, MUTED)
        self.canvas.blit(end, end.get_rect(topright=(box.right, box.bottom + 5)))

    def draw(self):
        self.canvas.fill(BACKGROUND)
        self.buttons.clear()
        if self.show_phase:
            self.draw_figure()
            return self.canvas
        self.text("Three prey policies", self.title, (20, 10))
        status = f"Seed {self.config.seed}     Tick {self.worlds[0].tick}"
        self.text(status, self.body, (21, 48), MUTED)
        self.text("Gold ring = direct witness     Gold trail = linked response     Gray trail = other copied or interpreted movement",
                  self.small, (20, 86), MUTED)
        if self.phase_path.is_file():
            self.button("phase", "Saved phase portraits", pygame.Rect(self.size[0] - 398, 23, 150, 28))
        for i, (action, label) in enumerate((("play", "Pause" if self.playing else "Run"),
                                              ("step", "Step"), ("reset", "Reset"))):
            rect = pygame.Rect(self.size[0] - 235 + i * 73, 23, 66, 32)
            self.button(action, label, rect)
        peak = max(max(s.prey, s.predators) for h in self.history for s in h)
        ceiling = max(10, ((peak + 9) // 10) * 10)
        width = (self.size[0] - 28) // len(self.worlds)
        for i, (world, samples) in enumerate(zip(self.worlds, self.history)):
            x, y = 14 + i * width, 112
            panel = pygame.Rect(x, y, width - 7, self.size[1] - y - 40)
            pygame.draw.rect(self.canvas, PANEL, panel, border_radius=8)
            label = CUE_LABELS[world.signals.cue]
            self.text(label, self.heading, (x + 14, y + 10))
            side = min(panel.width - 32, 260)
            self.draw_map(world, pygame.Rect(panel.centerx - side // 2, y + 44, side, side))
            self.text(f"Prey   {world.sample.prey}", self.body, (x + 24, y + side + 54), PREY)
            self.text(f"Predators   {world.sample.predators}", self.body, (x + 155, y + side + 54), PREDATOR)
            chart = pygame.Rect(x + 30, y + side + 108, panel.width - 55, 65)
            self.draw_history(samples, chart, ceiling)
            counts = world.signals.counts
            self.text(f"Changed moves   {counts.changed_moves:,}      Missed safe meals   {counts.missed_safe_meals:,}",
                          self.small, (x + 14, panel.bottom - 32))
        self.text("Green tiles have grass     |     Space   run / pause     |     Right arrow   step     |     R   reset",
                  self.small, (19, self.size[1] - 26), MUTED)
        return self.canvas


def launch(config, *, comparison_directory=None):
    pygame.display.init()
    pygame.font.init()
    try:
        viewer = Viewer(config, comparison_directory=comparison_directory)
        screen = pygame.display.set_mode(viewer.size, pygame.SCALED)
        pygame.display.set_caption("Predator-prey comparison")
        clock = pygame.time.Clock()
        elapsed = 0
        while True:
            elapsed += clock.tick(30)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                viewer.handle(event)
            if not viewer.playing:
                elapsed = 0
            elif elapsed >= 125:
                viewer.step()
                elapsed = 0
            screen.blit(viewer.draw(), (0, 0))
            pygame.display.flip()
    finally:
        pygame.quit()
