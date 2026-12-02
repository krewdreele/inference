"""Slow-motion replay of two perched bats with a shared call timeline."""

from os import environ

import numpy as np

from .bats import DT_MS, LABELS, POLICIES, Trial, simulate
from .bat_fit import ages_before
from .bat_forecast import HORIZON, risk_table

environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame


SIZE = (960, 592)
BG, PANEL = (19, 26, 34), (32, 44, 52)
INK, MUTED = (235, 236, 221), (163, 184, 182)
GOLD, CORAL = (243, 197, 112), (245, 125, 107)
COLORS = ((105, 213, 196), (161, 176, 239))


def watch(seed, steps, directory):
    trial = Trial.make(seed, steps)
    sessions = {p: simulate(trial, p) for p in POLICIES}
    risks = {}
    model_path = directory / "interference_model.npz"
    if model_path.is_file():
        with np.load(model_path, allow_pickle=False) as models:
            for p, session in sessions.items():
                a, b = ages_before(session.calls).T
                risks[p] = risk_table(models[p])[a, b]
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Two bats in a flight room")
        title = pygame.font.SysFont("segoeui", 25, bold=True)
        body = pygame.font.SysFont("segoeui", 17)
        small = pygame.font.SysFont("segoeui", 15)
        clock = pygame.time.Clock()
        t, index, elapsed, playing = 0, 2, 0, True
        graph = None
        path = directory / "acoustic_fit.png"

        def label(value, x, y, font=body, color=INK):
            screen.blit(font.render(value, True, color), (x, y))

        while True:
            elapsed += clock.tick(30)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    if graph is None:
                        return
                    graph = None
                elif event.key == pygame.K_p and path.is_file():
                    img = pygame.image.load(str(path))
                    rect = img.get_rect().fit(pygame.Rect(0, 0, SIZE[0], SIZE[1]-34))
                    graph = pygame.transform.smoothscale(img, rect.size), rect
                    playing = False
                elif graph is None:
                    if event.key == pygame.K_SPACE:
                        playing, elapsed = not playing, 0
                    elif event.key == pygame.K_RIGHT:
                        t, playing = min(t+1, steps-1), False
                    elif event.key == pygame.K_r:
                        t, elapsed, playing = 0, 0, True
                    elif event.key == pygame.K_c:
                        index = (index + 1) % len(POLICIES)
            if playing and elapsed >= 70:
                t, elapsed = min(t+1, steps-1), 0
                playing = t < steps-1
            screen.fill(BG)
            if graph is not None:
                screen.blit(*graph)
                label("Esc  Return to session", 20, SIZE[1]-30, small)
            else:
                policy = POLICIES[index]
                session = sessions[policy]
                label("Two bats in a flight room", 24, 14, title)
                label(f"{LABELS[policy]}     {t*DT_MS/1000:.2f} s     Seed {seed}", 585, 21)
                for b in (0, 1):
                    x = 24 + 466*b
                    center = x + 222
                    pygame.draw.rect(screen, PANEL, (x, 66, 446, 284), border_radius=10)
                    label(f"Bat {'AB'[b]}", x+15, 76, body, COLORS[b])
                    remaining = trial.to_pass[t, b]
                    desc = ("Position revealed" if trial.reveal[t, b] else
                            "Reveal before pass" if trial.pending[t, b] else "Tracking target")
                    label(desc, x+247, 78, small, MUTED)
                    # Two lateral tracks, with distance to the perch showing time to interception.
                    target_y = 235 - int(remaining * 2.55)
                    for s in (0, 1):
                        where = center + (2*s-1)*62
                        pygame.draw.line(screen, (69, 83, 88), (where, 115), (where, 248), 1)
                        if trial.side[t, b] == s:
                            pygame.draw.circle(screen, GOLD, (where, target_y), 6)
                    pygame.draw.line(screen, (151, 121, 88), (center-35, 269), (center+35, 269), 4)
                    wing = [(-28,-10),(-14,-8),(-6,-1),(-4,-11),(0,-7),(5,-11),(6,-1),
                            (14,-8),(28,-10),(20,-1),(13,0),(6,5),(1,7),(-5,5),(-12,0),(-20,-1)]
                    pygame.draw.polygon(screen, COLORS[b], [(center+dx,258+dy) for dx,dy in wing])
                    if session.calls[t, b]:
                        shade = CORAL if session.masked[t,b] else COLORS[b]
                        for radius in (22, 32):
                            pygame.draw.arc(screen, shade, (center-radius,253-radius,2*radius,2*radius),
                                            .55, 2.59, 2)
                    if policy == "fixed":
                        side = {0.: "left", .5: "none yet", 1.: "right"}[session.belief[t, b]]
                        label(f"Last observed side   {side}", x+15, 286)
                    else:
                        label(f"Belief target is right   {session.belief[t,b]:.0%}", x+15, 286)
                    if remaining == 0:
                        status = "Caught" if session.caught[t,b] else "Missed"
                    else:
                        status = f"Pass in {remaining*DT_MS} ms"
                    label(status, x+294, 286)
                    outcome = ("Masked echo" if session.masked[t,b] else
                               "Clear echo" if session.calls[t,b] else "Silent")
                    label(outcome, x+15, 317, small, CORAL if session.masked[t,b] else MUTED)
                label("Call history", 24, 370, title)
                label("Red marks an echo lost to interference", 590, 379, small, CORAL)
                for b in (0, 1):
                    y = 430 + 43*b
                    label(f"Bat {'AB'[b]}", 26, y-11, small, COLORS[b])
                    pygame.draw.line(screen, (67,79,88), (105,y), (928,y))
                    start = max(0,t-79)
                    for event_t in np.flatnonzero(session.calls[start:t+1,b])+start:
                        px = 928 - round((t-event_t)*10)
                        color = CORAL if session.masked[event_t,b] else COLORS[b]
                        pygame.draw.line(screen,color,(px,y-9),(px,y+9),3)
                label("Last 800 ms", 106, 492, small, MUTED)
                label("Now", 901, 492, small, MUTED)
                if policy in risks and t + HORIZON < steps:
                    label(f"Chance of a masked echo in the next 100 ms   {risks[policy][t+1]:.0%}",
                          24, 516, body, GOLD)
                controls = "Space  Pause/play      Right  Step      C  Controller      R  Replay      Esc  Exit"
                if path.is_file():
                    controls += "      P  Held-out fit"
                label(controls, 24, 549, small)
            pygame.display.flip()
    finally:
        pygame.display.quit()
