import pygame
from sys import exit
import random

GAME_WIDTH = 1075
GAME_HEIGHT = 725
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
TILE_SIZE = 25

pygame.init()
window = pygame.display.set_mode((GAME_WIDTH, GAME_HEIGHT))
pygame.display.set_caption("snek game")
clock = pygame.time.Clock()
score_font = pygame.font.Font(None, 36)

snake_velocity = (0, 0)
next_velocity = (0, 0)
score = 0

def get_rand_pos():
    # returns the top-left corner of a random tile
    x = random.randint(0, (GAME_WIDTH // TILE_SIZE) - 1) * TILE_SIZE
    y = random.randint(0, (GAME_HEIGHT // TILE_SIZE) - 1) * TILE_SIZE
    return (x, y)

food_pos = get_rand_pos()
snake_pos = get_rand_pos()
snake = [pygame.Rect(snake_pos[0], snake_pos[1], TILE_SIZE, TILE_SIZE)]

# Game loop
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()

        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            food_pos = get_rand_pos()

        if event.type == pygame.KEYDOWN:
            # ignore a key if it's the opposite of the current direction
            if event.key in (pygame.K_UP, pygame.K_w) and snake_velocity != (0, TILE_SIZE):
                next_velocity = (0, -TILE_SIZE)
            elif event.key in (pygame.K_DOWN, pygame.K_s) and snake_velocity != (0, -TILE_SIZE):
                next_velocity = (0, TILE_SIZE)
            elif event.key in (pygame.K_RIGHT, pygame.K_d) and snake_velocity != (-TILE_SIZE, 0):
                next_velocity = (TILE_SIZE, 0)
            elif event.key in (pygame.K_LEFT, pygame.K_a) and snake_velocity != (TILE_SIZE, 0):
                next_velocity = (-TILE_SIZE, 0)

    window.fill(BLACK)

    # draw food
    food_center = (food_pos[0] + TILE_SIZE // 2, food_pos[1] + TILE_SIZE // 2)
    pygame.draw.circle(window, RED, food_center, TILE_SIZE // 2)

    # draw snake
    for snake_part in snake:
        pygame.draw.rect(window, GREEN, snake_part)

    # draw score
    score_text = score_font.render(f"Score: {score}", True, WHITE)
    window.blit(score_text, (10, 10))

    # eating
    if snake[0].topleft == food_pos:
        food_pos = get_rand_pos()
        snake.append(snake[-1].copy())
        score += 1

    # move snake
    snake_velocity = next_velocity
    for i in range(len(snake) - 1, 0, -1):
        snake[i].topleft = snake[i - 1].topleft
    snake[0].move_ip(snake_velocity)

    # game over: hit the wall or hit yourself
    hit_wall = not window.get_rect().contains(snake[0])
    hit_self = snake[0].topleft in [part.topleft for part in snake[1:]]

    if hit_wall or hit_self:
        snake = [pygame.Rect(snake_pos[0], snake_pos[1], TILE_SIZE, TILE_SIZE)]
        snake_velocity = (0, 0)
        next_velocity = (0, 0)
        food_pos = get_rand_pos()
        score = 0

    pygame.display.update()
    clock.tick(10)