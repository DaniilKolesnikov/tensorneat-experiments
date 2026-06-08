"""Visualization module — no simulation imports."""

import colorsys
import numpy as np

try:
    import pygame
    _PYGAME_OK = True
except ImportError:
    _PYGAME_OK = False

_BG_COLOR    = (15,  15,  25)
_SIDEBAR_BG  = (25,  25,  40)
_FOOD_COLOR  = (80,  200, 80)
_PREDATOR_DOT = (220, 80,  80)
_ARROW_COLOR  = (200, 200, 200)


class PygameRenderer:
    def __init__(
        self,
        screen_w: int   = 1200,
        screen_h: int   = 900,
        world_w: float  = 800.0,
        world_h: float  = 800.0,
        sidebar_w: int  = 280,
    ):
        if not _PYGAME_OK:
            raise ImportError("pygame is required: uv add pygame")
        pygame.init()
        self.screen_w  = screen_w
        self.screen_h  = screen_h
        self.world_w   = world_w
        self.world_h   = world_h
        self.sidebar_w = sidebar_w
        self.view_w    = screen_w - sidebar_w
        self.screen    = pygame.display.set_mode((screen_w, screen_h))
        pygame.display.set_caption("Real-Time NEAT Evolution")
        self.font_sm   = pygame.font.SysFont("monospace", 11)
        self.font_md   = pygame.font.SysFont("monospace", 13)
        self._species_colors: dict[int, tuple] = {}

    # ── coordinate helpers ──────────────────────────────────────────────────

    def _w2s(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(x / self.world_w * self.view_w),
            int(y / self.world_h * self.screen_h),
        )

    def _get_species_color(self, sid: int) -> tuple:
        if sid not in self._species_colors:
            rng = np.random.default_rng(abs(sid) + 1)
            h   = float(rng.uniform(0.0, 1.0))
            r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
            self._species_colors[sid] = (int(r * 255), int(g * 255), int(b * 255))
        return self._species_colors[sid]

    # ── public API ──────────────────────────────────────────────────────────

    def render(self, render_data: dict) -> bool:
        """Draw one frame. Returns False when the user closes the window."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        self.screen.fill(_BG_COLOR)
        pygame.draw.rect(
            self.screen, _SIDEBAR_BG,
            (self.view_w, 0, self.sidebar_w, self.screen_h)
        )
        self._draw_world(render_data)
        self._draw_sidebar(render_data)
        pygame.display.flip()
        return True

    def close(self):
        pygame.quit()

    # ── drawing helpers ─────────────────────────────────────────────────────

    def _draw_world(self, d: dict):
        food_pos   = d["food_positions"]
        food_alive = d["food_alive"]
        for fi in range(len(food_pos)):
            if food_alive[fi]:
                sx, sy = self._w2s(food_pos[fi, 0], food_pos[fi, 1])
                pygame.draw.circle(self.screen, _FOOD_COLOR, (sx, sy), 3)

        positions   = d["positions"]
        angles      = d["angles"]
        energies    = d["energies"]
        alive       = d["alive"]
        species_ids = d["species_ids"]
        traits      = d["traits"]

        for i in np.where(alive)[0]:
            sx, sy = self._w2s(positions[i, 0], positions[i, 1])
            size   = float(traits[i, 2])
            sid    = int(species_ids[i])
            angle  = float(angles[i])
            energy = float(energies[i])

            radius     = max(3, int(4 * size))
            base_color = self._get_species_color(sid)
            ef         = max(0.3, min(1.0, energy / 100.0))
            color      = tuple(int(c * ef) for c in base_color)

            pygame.draw.circle(self.screen, color, (sx, sy), radius)

            ex = sx + int(np.cos(angle) * (radius + 3))
            ey = sy + int(np.sin(angle) * (radius + 3))
            pygame.draw.line(self.screen, _ARROW_COLOR, (sx, sy), (ex, ey), 1)

            # Red dot for predators
            if traits[i, 0] > 0.6:
                pygame.draw.circle(self.screen, _PREDATOR_DOT, (sx, sy), 2)

    def _draw_sidebar(self, d: dict):
        stats = d.get("stats", {})
        x0    = self.view_w + 10
        y     = 10

        def line(text: str, color=(180, 180, 210)):
            nonlocal y
            self.screen.blit(self.font_md.render(text, True, color), (x0, y))
            y += 18

        def sep():
            nonlocal y
            pygame.draw.line(
                self.screen, (55, 55, 75),
                (self.view_w + 4, y + 3), (self.screen_w - 4, y + 3), 1
            )
            y += 10

        line("NEAT Evolution", (220, 220, 255))
        sep()
        line(f"Step:    {d['step_count']:>9,}")
        line(f"Alive:   {stats.get('alive_count', 0):>9}")
        line(f"Species: {stats.get('species_count', 0):>9}")
        sep()
        line(f"Food:    {int(d['food_alive'].sum()):>9}")
        sep()
        line(f"Births:  {stats.get('total_births', 0):>9,}")
        line(f"Deaths:  {stats.get('total_deaths', 0):>9,}")
        sep()
        line(f"FPS:     {stats.get('fps', 0.0):>9.1f}")

        # Species color legend
        if y < self.screen_h - 50:
            sep()
            line("Species:", (150, 150, 180))
            for sid, color in list(self._species_colors.items())[:12]:
                pygame.draw.circle(self.screen, color, (x0 + 6, y + 6), 5)
                self.screen.blit(
                    self.font_sm.render(f"  #{sid}", True, (140, 140, 165)),
                    (x0 + 12, y)
                )
                y += 13


class TerminalStats:
    def __init__(self, print_interval: int = 200):
        self.print_interval = print_interval

    def update(self, step: int, stats: dict):
        if step % self.print_interval == 0:
            print(
                f"[step {step:>9,}]  "
                f"alive={stats.get('alive_count', 0):>4}  "
                f"species={stats.get('species_count', 0):>3}  "
                f"births={stats.get('total_births', 0):>7,}  "
                f"deaths={stats.get('total_deaths', 0):>7,}  "
                f"fps={stats.get('fps', 0.0):.1f}"
            )
