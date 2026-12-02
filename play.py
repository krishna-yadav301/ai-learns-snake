import torch

from agent import QNet          # your agent.py (must be in the same folder)
from snakeai import SnakeGame

model = QNet()
model.load_state_dict(torch.load("best.pth"))
model.eval()

game = SnakeGame(render=True, speed=15)   # raise speed for faster playback

scores, mean_scores = [], []
game.chart_scores = scores        # the game draws these as a chart in its window
game.chart_means = mean_scores

while True:
    state = game.reset()
    done = False
    while not done:
        with torch.no_grad():
            q = model(torch.tensor(state, dtype=torch.float))
        action = [0, 0, 0]
        action[torch.argmax(q).item()] = 1      # always the best move, no randomness
        state, reward, done = game.step(action)

    scores.append(game.score)
    mean_scores.append(sum(scores) / len(scores))
    print(f"Game {len(scores)} over, score = {game.score}")