"""
energy_hunters_env.py – Full PettingZoo ParallelEnv for Energy Hunters.

A 10x10 grid world where 3 agents compete to collect batteries.
Batteries restore energy; moving costs energy. The agent with the
most batteries collected wins.

Features:
- Particle effects on battery pickup
- Floating score text
- Animated pulsing batteries
- Smooth agent rendering with trail effects
- Dark cyberpunk-style HUD
- Walls as obstacles
"""

import numpy as np
import pygame
import math
import random
from pettingzoo import ParallelEnv
from gymnasium import spaces


# ── Particle system ─────────────────────────────────────────────────────────

class Particle:
    """A small animated particle for visual effects."""

    def __init__(self, x, y, color, vx=None, vy=None, life=30, radius=4):
        self.x = x
        self.y = y
        self.color = color
        self.vx = vx if vx is not None else random.uniform(-3, 3)
        self.vy = vy if vy is not None else random.uniform(-3, 3)
        self.life = life
        self.max_life = life
        self.radius = radius

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.15  # gravity
        self.vx *= 0.95  # friction
        self.life -= 1

    def draw(self, surface):
        alpha = int(255 * (self.life / self.max_life))
        r = max(1, int(self.radius * (self.life / self.max_life)))
        color = (*self.color[:3], alpha)
        surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(surf, color, (r, r), r)
        surface.blit(surf, (int(self.x) - r, int(self.y) - r))

    @property
    def alive(self):
        return self.life > 0


class FloatingText:
    """Floating text that rises and fades out (e.g. '+1' on pickup)."""

    def __init__(self, x, y, text, color, font):
        self.x = x
        self.y = y
        self.text = text
        self.color = color
        self.font = font
        self.life = 50
        self.max_life = 50

    def update(self):
        self.y -= 1.5
        self.life -= 1

    def draw(self, surface):
        alpha = int(255 * (self.life / self.max_life))
        surf = self.font.render(self.text, True, self.color)
        surf.set_alpha(alpha)
        surface.blit(surf, (int(self.x), int(self.y)))

    @property
    def alive(self):
        return self.life > 0


# ── Helpers ─────────────────────────────────────────────────────────────────

def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    return tuple(int(lerp(c1[i], c2[i], t)) for i in range(3))


# ── Environment ─────────────────────────────────────────────────────────────

class EnergyHuntersEnv(ParallelEnv):
    """
    Energy Hunters – a competitive multi-agent battery-collecting game.

    Actions: 0=up, 1=down, 2=left, 3=right, 4=stay
    Observation: 10x10x5 grid
        channel 0: walls (1 = wall)
        channel 1: batteries (1 = battery present)
        channel 2: self position (1 = here)
        channel 3: other agents (1 = occupied)
        channel 4: energy level (normalized)
    """

    metadata = {"render_modes": ["human"], "name": "energy_hunters_v2"}

    # Grid / display constants
    CELL = 64
    HUD_H = 120
    GRID = 10
    N_AGENTS = 3
    MAX_ENERGY = 80
    MAX_STEPS = 500
    NUM_WALLS = 12
    NUM_BATTERIES = 5

    # Colors
    BG = (12, 14, 20)
    GRID_COL = (28, 32, 48)
    WALL_COL = (55, 60, 80)
    WALL_EDGE = (80, 90, 120)
    BATTERY_COL = (255, 220, 0)
    BATTERY_GLOW = (255, 180, 0)
    HUD_BG = (18, 20, 32)

    AGENT_COLORS = {
        "agent_0": (255, 70, 70),
        "agent_1": (70, 200, 255),
        "agent_2": (130, 255, 100),
    }

    AGENT_NAMES = {
        "agent_0": "RED",
        "agent_1": "CYAN",
        "agent_2": "GRN",
    }

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.agents = ["agent_0", "agent_1", "agent_2"]
        self.possible_agents = self.agents[:]

        self.window = None
        self.clock = None
        self._fonts = {}
        self._step_count = 0

        # Particles & floating texts
        self._particles = []
        self._floats = []

        self.action_spaces = {a: spaces.Discrete(5) for a in self.agents}
        self.observation_spaces = {
            a: spaces.Box(0, 1, shape=(self.GRID, self.GRID, 5), dtype=np.float32)
            for a in self.agents
        }

    # ── Safe font loading ───────────────────────────────────────────────────
    def _font(self, size):
        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()
        if size not in self._fonts:
            self._fonts[size] = pygame.font.SysFont("consolas", size, bold=True)
        return self._fonts[size]

    # ── RESET ───────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.agents = self.possible_agents[:]
        self._step_count = 0
        self._particles = []
        self._floats = []

        # Generate walls (avoid spawning on edges for fairness)
        self.walls = set()
        while len(self.walls) < self.NUM_WALLS:
            w = (np.random.randint(1, self.GRID - 1), np.random.randint(1, self.GRID - 1))
            self.walls.add(w)

        # Spawn agents on non-wall cells
        self.agent_positions = {}
        self.prev_positions = {}
        for a in self.agents:
            while True:
                pos = np.array([np.random.randint(0, self.GRID),
                                np.random.randint(0, self.GRID)])
                if tuple(pos) not in self.walls:
                    self.agent_positions[a] = pos
                    self.prev_positions[a] = pos.copy()
                    break

        self.energies = {a: self.MAX_ENERGY for a in self.agents}
        self.scores = {a: 0 for a in self.agents}

        # Spawn batteries on non-wall, non-agent cells
        self.batteries = []
        occupied = set(tuple(p) for p in self.agent_positions.values())
        while len(self.batteries) < self.NUM_BATTERIES:
            b = np.array([np.random.randint(0, self.GRID),
                          np.random.randint(0, self.GRID)])
            if tuple(b) not in self.walls and tuple(b) not in occupied:
                self.batteries.append(b)

        return self._get_obs(), {a: {} for a in self.agents}

    # ── STEP ────────────────────────────────────────────────────────────────
    def step(self, actions):
        rewards = {a: 0.0 for a in self.agents}
        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: {} for a in self.agents}

        self._step_count += 1

        # Movement directions: 0=up, 1=down, 2=left, 3=right, 4=stay
        moves = {
            0: np.array([0, -1]),
            1: np.array([0, 1]),
            2: np.array([-1, 0]),
            3: np.array([1, 0]),
            4: np.array([0, 0]),
        }

        for agent in list(self.agents):
            if agent not in actions:
                continue

            action = actions[agent]
            self.prev_positions[agent] = self.agent_positions[agent].copy()

            move = moves.get(action, np.array([0, 0]))
            new_pos = self.agent_positions[agent] + move
            new_pos = np.clip(new_pos, 0, self.GRID - 1)

            # Wall collision check
            if tuple(new_pos) in self.walls:
                new_pos = self.agent_positions[agent].copy()
                rewards[agent] -= 0.3  # penalty for hitting wall

            self.agent_positions[agent] = new_pos

            # Energy cost
            if action == 4:
                self.energies[agent] -= 0.3  # staying is cheaper
            else:
                self.energies[agent] -= 0.5

            # Small survival reward
            rewards[agent] += 0.05

            # Battery collection
            collected = False
            for i, b in enumerate(self.batteries):
                if np.array_equal(new_pos, b):
                    # Reward for collection
                    rewards[agent] += 15.0
                    self.energies[agent] = min(self.MAX_ENERGY,
                                               self.energies[agent] + 25)
                    self.scores[agent] += 1
                    collected = True

                    # Spawn particle effect
                    cx = int(new_pos[0]) * self.CELL + self.CELL // 2
                    cy = int(new_pos[1]) * self.CELL + self.CELL // 2
                    color = self.AGENT_COLORS[agent]
                    for _ in range(12):
                        self._particles.append(
                            Particle(cx, cy, color, life=random.randint(20, 40),
                                     radius=random.randint(3, 6))
                        )
                    # Floating text
                    self._floats.append(
                        FloatingText(cx - 10, cy - 20, "+1",
                                     self.BATTERY_COL, self._font(20))
                    )

                    # Respawn battery
                    occupied = set(tuple(p) for p in self.agent_positions.values())
                    occupied.update(self.walls)
                    while True:
                        nb = np.array([np.random.randint(0, self.GRID),
                                       np.random.randint(0, self.GRID)])
                        if tuple(nb) not in occupied:
                            self.batteries[i] = nb
                            break
                    break

            # Proximity reward: encourage moving toward nearest battery
            if not collected and self.batteries:
                dists = [np.abs(new_pos - b).sum() for b in self.batteries]
                min_dist = min(dists)
                # Small reward for being close
                rewards[agent] += max(0, (self.GRID - min_dist) / self.GRID) * 0.3

            # Penalty for running out of energy
            if self.energies[agent] <= 0:
                self.energies[agent] = 0
                rewards[agent] -= 10.0
                terminations[agent] = True

        # Truncate if max steps reached
        if self._step_count >= self.MAX_STEPS:
            for a in self.agents:
                truncations[a] = True

        # Remove dead agents
        self.agents = [a for a in self.agents if not terminations[a] and not truncations[a]]

        return self._get_obs(), rewards, terminations, truncations, infos

    # ── OBSERVATION ─────────────────────────────────────────────────────────
    def _get_obs(self):
        obs = {}
        for agent in self.possible_agents:
            grid = np.zeros((self.GRID, self.GRID, 5), dtype=np.float32)

            # Channel 0: walls
            for w in self.walls:
                grid[w[0], w[1], 0] = 1.0

            # Channel 1: batteries
            for b in self.batteries:
                grid[b[0], b[1], 1] = 1.0

            # Channel 2: self position
            if agent in self.agent_positions:
                pos = self.agent_positions[agent]
                grid[pos[0], pos[1], 2] = 1.0

            # Channel 3: other agents
            for other in self.possible_agents:
                if other != agent and other in self.agent_positions:
                    opos = self.agent_positions[other]
                    grid[opos[0], opos[1], 3] = 1.0

            # Channel 4: energy level (normalized)
            energy_norm = self.energies.get(agent, 0) / self.MAX_ENERGY
            grid[:, :, 4] = energy_norm

            obs[agent] = grid

        return obs

    # ── RENDER ──────────────────────────────────────────────────────────────
    def render(self):
        if self.render_mode != "human":
            return

        W = self.CELL * self.GRID
        H = W + self.HUD_H

        if self.window is None:
            pygame.init()
            pygame.display.set_caption("⚡ Energy Hunters")
            self.window = pygame.display.set_mode((W, H))
            self.clock = pygame.time.Clock()

        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        surface = self.window
        surface.fill(self.BG)

        # ── Draw grid lines ───────────────────
        for x in range(self.GRID + 1):
            pygame.draw.line(surface, self.GRID_COL,
                             (x * self.CELL, 0), (x * self.CELL, W), 1)
        for y in range(self.GRID + 1):
            pygame.draw.line(surface, self.GRID_COL,
                             (0, y * self.CELL), (W, y * self.CELL), 1)

        # ── Draw walls ────────────────────────
        for wx, wy in self.walls:
            rect = pygame.Rect(wx * self.CELL + 2, wy * self.CELL + 2,
                               self.CELL - 4, self.CELL - 4)
            pygame.draw.rect(surface, self.WALL_COL, rect, border_radius=6)
            pygame.draw.rect(surface, self.WALL_EDGE, rect, 2, border_radius=6)

        # ── Draw batteries (pulsing glow) ─────
        t = pygame.time.get_ticks() / 1000.0
        for b in self.batteries:
            cx = b[0] * self.CELL + self.CELL // 2
            cy = b[1] * self.CELL + self.CELL // 2
            pulse = 1.0 + 0.25 * math.sin(t * 4 + b[0] + b[1])
            r_glow = int(18 * pulse)
            r_core = int(10 * pulse)

            # Outer glow
            glow_surf = pygame.Surface((r_glow * 2, r_glow * 2), pygame.SRCALPHA)
            pygame.draw.circle(glow_surf, (*self.BATTERY_GLOW, 60),
                               (r_glow, r_glow), r_glow)
            surface.blit(glow_surf, (cx - r_glow, cy - r_glow))

            # Core
            pygame.draw.circle(surface, self.BATTERY_COL, (cx, cy), r_core)

            # Lightning bolt icon
            bolt_font = self._font(16)
            bolt = bolt_font.render("⚡", True, (255, 255, 255))
            surface.blit(bolt, (cx - bolt.get_width() // 2,
                                cy - bolt.get_height() // 2))

        # ── Draw agents ───────────────────────
        for agent in self.possible_agents:
            if agent not in self.agent_positions:
                continue

            pos = self.agent_positions[agent]
            color = self.AGENT_COLORS[agent]
            cx = int(pos[0]) * self.CELL + self.CELL // 2
            cy = int(pos[1]) * self.CELL + self.CELL // 2

            # Agent body (rounded rect)
            agent_rect = pygame.Rect(
                cx - self.CELL // 3, cy - self.CELL // 3,
                self.CELL * 2 // 3, self.CELL * 2 // 3
            )
            pygame.draw.rect(surface, color, agent_rect, border_radius=10)

            # Inner highlight
            highlight = lerp_color(color, (255, 255, 255), 0.3)
            inner_rect = pygame.Rect(
                cx - self.CELL // 5, cy - self.CELL // 5,
                self.CELL * 2 // 5, self.CELL * 2 // 5
            )
            pygame.draw.rect(surface, highlight, inner_rect, border_radius=6)

            # Agent label
            label = self._font(12).render(self.AGENT_NAMES[agent], True, (255, 255, 255))
            surface.blit(label, (cx - label.get_width() // 2, cy + self.CELL // 3 + 2))

            # Energy bar above agent
            bar_w = self.CELL * 2 // 3
            bar_h = 5
            bar_x = cx - bar_w // 2
            bar_y = cy - self.CELL // 3 - 10
            energy_ratio = max(0, self.energies.get(agent, 0) / self.MAX_ENERGY)

            pygame.draw.rect(surface, (40, 40, 40),
                             (bar_x, bar_y, bar_w, bar_h), border_radius=2)
            bar_color = lerp_color((255, 50, 50), (50, 255, 50), energy_ratio)
            pygame.draw.rect(surface, bar_color,
                             (bar_x, bar_y, int(bar_w * energy_ratio), bar_h),
                             border_radius=2)

        # ── Particles ─────────────────────────
        for p in self._particles:
            p.update()
            p.draw(surface)
        self._particles = [p for p in self._particles if p.alive]

        # ── Floating texts ────────────────────
        for ft in self._floats:
            ft.update()
            ft.draw(surface)
        self._floats = [ft for ft in self._floats if ft.alive]

        # ── HUD ───────────────────────────────
        hud_rect = pygame.Rect(0, W, W, self.HUD_H)
        pygame.draw.rect(surface, self.HUD_BG, hud_rect)
        pygame.draw.line(surface, (50, 55, 80), (0, W), (W, W), 2)

        # Title
        title = self._font(14).render(
            f"ENERGY HUNTERS  |  Step {self._step_count}/{self.MAX_STEPS}", True,
            (150, 160, 200))
        surface.blit(title, (10, W + 5))

        # Agent stats
        for i, agent in enumerate(self.possible_agents):
            color = self.AGENT_COLORS[agent]
            name = self.AGENT_NAMES[agent]
            score = self.scores.get(agent, 0)
            energy = self.energies.get(agent, 0)
            alive = agent in self.agents

            x_off = 10 + i * (W // 3)
            y_off = W + 28

            # Name
            status = "" if alive else " [DEAD]"
            name_surf = self._font(16).render(f"{name}{status}", True, color)
            surface.blit(name_surf, (x_off, y_off))

            # Score
            score_surf = self._font(13).render(f"Score: {score}", True, (200, 200, 220))
            surface.blit(score_surf, (x_off, y_off + 22))

            # Energy bar
            bar_w = W // 3 - 30
            bar_h = 10
            bar_x = x_off
            bar_y = y_off + 44
            energy_ratio = max(0, energy / self.MAX_ENERGY)

            pygame.draw.rect(surface, (40, 40, 50),
                             (bar_x, bar_y, bar_w, bar_h), border_radius=4)
            bar_color = lerp_color((255, 50, 50), (50, 255, 50), energy_ratio)
            pygame.draw.rect(surface, bar_color,
                             (bar_x, bar_y, int(bar_w * energy_ratio), bar_h),
                             border_radius=4)

            # Energy text
            e_text = self._font(11).render(f"{energy:.0f}/{self.MAX_ENERGY}", True,
                                           (160, 165, 190))
            surface.blit(e_text, (bar_x + bar_w + 4, bar_y - 2))

        pygame.display.flip()
        self.clock.tick(12)

    # ── GAME OVER SCREEN ────────────────────────────────────────────────────
    def render_game_over(self):
        if self.window is None:
            return

        W = self.CELL * self.GRID
        H = W + self.HUD_H
        surface = self.window

        # Semi-transparent overlay
        overlay = pygame.Surface((W, H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        surface.blit(overlay, (0, 0))

        # Title
        title = self._font(36).render("GAME OVER", True, (255, 220, 60))
        surface.blit(title, (W // 2 - title.get_width() // 2, H // 4))

        # Scores
        sorted_agents = sorted(self.possible_agents,
                                key=lambda a: self.scores.get(a, 0), reverse=True)
        for i, agent in enumerate(sorted_agents):
            color = self.AGENT_COLORS[agent]
            name = self.AGENT_NAMES[agent]
            score = self.scores.get(agent, 0)
            medal = ["🥇", "🥈", "🥉"][i] if i < 3 else ""

            text = self._font(22).render(
                f"{medal} {name}: {score} batteries", True, color)
            surface.blit(text, (W // 2 - text.get_width() // 2,
                                H // 4 + 60 + i * 40))

        pygame.display.flip()
        pygame.time.wait(3000)

    # ── CLOSE ───────────────────────────────────────────────────────────────
    def close(self):
        if self.window:
            pygame.quit()
            self.window = None
            self._fonts = {}
