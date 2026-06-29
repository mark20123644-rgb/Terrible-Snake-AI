import pygame
import random
import numpy as np

class SnakeGame:
    def __init__(self, start_size=15, max_size=200, cell_size=20, speed=50):
        pygame.init()
        self.start_size = start_size
        self.max_size = max_size
        self.cell_size = cell_size
        self.speed = speed
        self.grid_width = start_size
        self.grid_height = start_size
        self.screen = pygame.display.set_mode((800, 600))
        pygame.display.set_caption("Snake AI - Расширяющееся поле")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 28)
        self.info_label = ""
        self.reset()

    def reset(self):
        self.grid_width = self.start_size
        self.grid_height = self.start_size
        center_x = self.grid_width // 2
        center_y = self.grid_height // 2
        self.snake = [(center_x, center_y), (center_x - 1, center_y), (center_x - 2, center_y)]
        self.direction = (1, 0)
        self.score = 0
        self.steps = 0
        self.steps_since_apple = 0
        self.game_over = False
        self._place_apple()
        return self.get_state()

    def _expand_field(self):
        if len(self.snake) > self.grid_width - 4:
            self.grid_width = min(self.grid_width + 5, self.max_size)
            self.grid_height = min(self.grid_height + 5, self.max_size)

    def _place_apple(self):
        while True:
            self.apple = (random.randint(0, self.grid_width - 1), random.randint(0, self.grid_height - 1))
            if self.apple not in self.snake:
                break

    def set_labels(self, episode, target):
        self.info_label = f"Ep: {episode}  |  {target}"

    def get_state(self):
        head_x, head_y = self.snake[0]
        point_straight = (head_x + self.direction[0], head_y + self.direction[1])
        if self.direction == (1, 0): right_dir = (0, 1)
        elif self.direction == (-1, 0): right_dir = (0, -1)
        elif self.direction == (0, -1): right_dir = (1, 0)
        else: right_dir = (-1, 0)
        left_dir = (-right_dir[0], -right_dir[1])
        point_right = (head_x + right_dir[0], head_y + right_dir[1])
        point_left = (head_x + left_dir[0], head_y + left_dir[1])
        danger_straight = self._is_danger(point_straight)
        danger_right = self._is_danger(point_right)
        danger_left = self._is_danger(point_left)
        dir_up = self.direction == (0, -1)
        dir_down = self.direction == (0, 1)
        dir_left = self.direction == (-1, 0)
        dir_right = self.direction == (1, 0)
        apple_x, apple_y = self.apple
        apple_left = apple_x < head_x
        apple_right = apple_x > head_x
        apple_up = apple_y < head_y
        apple_down = apple_y > head_y
        state = [danger_straight, danger_right, danger_left, dir_up, dir_down, dir_left, dir_right, apple_left, apple_right, apple_up, apple_down]
        return np.array(state, dtype=np.float32)

    def _is_danger(self, point):
        x, y = point
        if x < 0 or x >= self.grid_width or y < 0 or y >= self.grid_height: return True
        if point in self.snake[:-1]: return True
        return False

    def step(self, action):
        self.steps += 1
        self.steps_since_apple += 1
        if action == 1:
            if self.direction == (1, 0): self.direction = (0, 1)
            elif self.direction == (-1, 0): self.direction = (0, -1)
            elif self.direction == (0, -1): self.direction = (1, 0)
            else: self.direction = (-1, 0)
        elif action == 2:
            if self.direction == (1, 0): self.direction = (0, -1)
            elif self.direction == (-1, 0): self.direction = (0, 1)
            elif self.direction == (0, -1): self.direction = (-1, 0)
            else: self.direction = (1, 0)
        head_x, head_y = self.snake[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])
        reward = 0
        game_over = False
        if (new_head[0] < 0 or new_head[0] >= self.grid_width or new_head[1] < 0 or new_head[1] >= self.grid_height or new_head in self.snake):
            game_over = True
            reward = -10
            return self.get_state(), reward, game_over
        self.snake.insert(0, new_head)
        if new_head == self.apple:
            self.score += 1
            reward = 10
            self._expand_field()
            self._place_apple()
            self.steps_since_apple = 0
        else:
            self.snake.pop()
            reward = 0
        if self.steps_since_apple > 200:
            game_over = True
            reward = -5
        return self.get_state(), reward, game_over

    def render(self):
        # Камера следует за головой
        head_x, head_y = self.snake[0]
        view_w, view_h = 800 // self.cell_size, 600 // self.cell_size
        cam_x = max(0, min(head_x - view_w//2, self.grid_width - view_w))
        cam_y = max(0, min(head_y - view_h//2, self.grid_height - view_h))
        
        self.screen.fill((0, 0, 0))
        
        for i, segment in enumerate(self.snake):
            x = (segment[0] - cam_x) * self.cell_size
            y = (segment[1] - cam_y) * self.cell_size
            if 0 <= x < 800 and 0 <= y < 600:
                color = (0, 255, 0) if i == 0 else (0, 200, 0)
                pygame.draw.rect(self.screen, color, (x, y, self.cell_size - 1, self.cell_size - 1))
        
        ax = (self.apple[0] - cam_x) * self.cell_size
        ay = (self.apple[1] - cam_y) * self.cell_size
        if 0 <= ax < 800 and 0 <= ay < 600:
            pygame.draw.rect(self.screen, (255, 0, 0), (ax, ay, self.cell_size - 1, self.cell_size - 1))
        
        score_text = self.font.render(f"Apples: {self.score}  Field: {self.grid_width}x{self.grid_height}", True, (255, 255, 255))
        self.screen.blit(score_text, (10, 10))
        
        if self.info_label:
            info_text = self.font.render(self.info_label, True, (255, 255, 0))
            self.screen.blit(info_text, (10, 35))
        
        pygame.display.flip()
        self.clock.tick(self.speed)

    def close(self):
        pygame.quit()
