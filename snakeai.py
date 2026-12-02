import random
import numpy as np
import pygame

GAME_WIDTH = 1075
GAME_HEIGHT = 725
TILE_SIZE = 25

RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

# Clockwise order, so "turn right" = index + 1 and "turn left" = index - 1
DIRECTIONS = [(TILE_SIZE, 0), (0, TILE_SIZE), (-TILE_SIZE, 0), (0, -TILE_SIZE)]  # R, D, L, U


class SnakeGame:
    def __init__(self, render=True, speed=10):
        self.render_enabled = render
        self.speed = speed
        if self.render_enabled:
            pygame.init()
            self.window = pygame.display.set_mode((GAME_WIDTH, GAME_HEIGHT))
            pygame.display.set_caption("snek game")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 36)
            self.small_font = pygame.font.Font(None, 20)
        self.chart_scores = []   # filled in by agent.py / play.py
        self.chart_means = []
        self.reset()

    # ---------- core API ----------
    def reset(self):
        """Start a new game and return the initial state."""
        start = (
            (GAME_WIDTH // TILE_SIZE // 2) * TILE_SIZE,
            (GAME_HEIGHT // TILE_SIZE // 2) * TILE_SIZE,
        )
        self.snake = [start]          # list of (x, y) top-left positions, head first
        self.dir_idx = 0              # start moving right
        self.score = 0
        self.frame_iteration = 0
        self.food = self._place_food()
        return self.get_state()

    def step(self, action):
        """
        action: [1,0,0] straight, [0,1,0] turn right, [0,0,1] turn left
        returns (state, reward, done)
        """
        self.frame_iteration += 1

        if self.render_enabled:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit

        # 1. update direction from the relative action
        if action[1] == 1:
            self.dir_idx = (self.dir_idx + 1) % 4
        elif action[2] == 1:
            self.dir_idx = (self.dir_idx - 1) % 4
        dx, dy = DIRECTIONS[self.dir_idx]

        # 2. move: add a new head
        head = (self.snake[0][0] + dx, self.snake[0][1] + dy)
        self.snake.insert(0, head)

        # 3. check game over (hit something, or wandering too long without eating)
        reward = 0
        done = False
        if self.is_collision(head, ignore_head=True) or self.frame_iteration > 100 * len(self.snake):
            return self.get_state(), -10, True

        # 4. eat food (keep the tail = grow) or just move (drop the tail)
        if head == self.food:
            self.score += 1
            reward = 10
            self.frame_iteration = 0
            self.food = self._place_food()
        else:
            self.snake.pop()

        if self.render_enabled:
            self.render()
        return self.get_state(), reward, done

    # ---------- helpers ----------
    def _place_food(self):
        while True:
            pos = (
                random.randint(0, GAME_WIDTH // TILE_SIZE - 1) * TILE_SIZE,
                random.randint(0, GAME_HEIGHT // TILE_SIZE - 1) * TILE_SIZE,
            )
            if pos not in self.snake:
                return pos

    def is_collision(self, pt, ignore_head=False):
        x, y = pt
        if x < 0 or x > GAME_WIDTH - TILE_SIZE or y < 0 or y > GAME_HEIGHT - TILE_SIZE:
            return True
        body = self.snake[1:] if ignore_head else self.snake
        return pt in body

    def get_state(self):
        """11 values: danger (straight, right, left), direction (4), food location (4)."""
        head = self.snake[0]

        def point_after(idx):
            dx, dy = DIRECTIONS[idx % 4]
            return (head[0] + dx, head[1] + dy)

        danger_straight = self.is_collision(point_after(self.dir_idx))
        danger_right = self.is_collision(point_after(self.dir_idx + 1))
        danger_left = self.is_collision(point_after(self.dir_idx - 1))

        state = [
            danger_straight,
            danger_right,
            danger_left,
            # current direction
            self.dir_idx == 2,  # left
            self.dir_idx == 0,  # right
            self.dir_idx == 3,  # up
            self.dir_idx == 1,  # down
            # food location relative to head
            self.food[0] < head[0],  # food left
            self.food[0] > head[0],  # food right
            self.food[1] < head[1],  # food up
            self.food[1] > head[1],  # food down
        ]
        return np.array(state, dtype=int)

    def draw_chart(self):
        """Line chart of score (blue) and mean score (yellow) per game, top-right corner."""
        if len(self.chart_scores) < 2:
            return
        x0, y0, w, h = GAME_WIDTH - 320, 10, 300, 150
        pygame.draw.rect(self.window, (20, 20, 20), (x0, y0, w, h))
        pygame.draw.rect(self.window, WHITE, (x0, y0, w, h), 1)
        top = max(1, max(self.chart_scores))

        def points(values):
            n = len(values)
            return [
                (x0 + 5 + (w - 10) * i / (n - 1), y0 + h - 5 - (h - 25) * v / top)
                for i, v in enumerate(values)
            ]

        pygame.draw.lines(self.window, (120, 120, 255), False, points(self.chart_scores), 1)
        if len(self.chart_means) >= 2:
            pygame.draw.lines(self.window, (255, 200, 0), False, points(self.chart_means), 2)
        label = f"games {len(self.chart_scores)}  max {top}  (blue=score, yellow=mean)"
        self.window.blit(self.small_font.render(label, True, WHITE), (x0 + 5, y0 + 4))

    def render(self):
        self.window.fill(BLACK)
        center = (self.food[0] + TILE_SIZE // 2, self.food[1] + TILE_SIZE // 2)
        pygame.draw.circle(self.window, RED, center, TILE_SIZE // 2)
        for x, y in self.snake:
            pygame.draw.rect(self.window, GREEN, pygame.Rect(x, y, TILE_SIZE, TILE_SIZE))
        self.window.blit(self.font.render(f"Score: {self.score}", True, WHITE), (10, 10))
        self.draw_chart()
        pygame.display.update()
        self.clock.tick(self.speed)


# Quick test: a random agent plays a few games
if __name__ == "__main__":
    game = SnakeGame(render=True, speed=30)
    for episode in range(5):
        state = game.reset()
        done = False
        while not done:
            action = [0, 0, 0]
            action[random.randint(0, 2)] = 1
            state, reward, done = game.step(action)
        print(f"Game {episode + 1} over, score = {game.score}")