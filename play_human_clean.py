import pygame
from snake_game import SnakeGame
from collections import deque

def main():
    pygame.init()
    game = SnakeGame(start_size=20, max_size=200, speed=8)
    game.set_labels("РУЧНОЕ УПРАВЛЕНИЕ", "Стрелки / WASD")
    game.reset()
    clock = pygame.time.Clock()
    
    direction_queue = deque()
    current_dir = game.direction

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                new_dir = None
                if event.key in (pygame.K_UP, pygame.K_w):
                    new_dir = (0, -1)
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    new_dir = (0, 1)
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    new_dir = (-1, 0)
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    new_dir = (1, 0)
                
                if new_dir is not None:
                    if new_dir != (-current_dir[0], -current_dir[1]):
                        direction_queue.append(new_dir)

        if direction_queue:
            next_dir = direction_queue.popleft()
            if next_dir != (-current_dir[0], -current_dir[1]):
                current_dir = next_dir
                game.direction = current_dir

        head_x, head_y = game.snake[0]
        new_head = (head_x + game.direction[0], head_y + game.direction[1])
        game_over = False

        if (new_head[0] < 0 or new_head[0] >= game.grid_width or
            new_head[1] < 0 or new_head[1] >= game.grid_height or
            new_head in game.snake):
            game_over = True
        else:
            game.snake.insert(0, new_head)
            if new_head == game.apple:
                game.score += 1
                game._expand_field()
                game._place_apple()
                game.steps_since_apple = 0
            else:
                game.snake.pop()

        game.render()
        clock.tick(game.speed)

        if game_over:
            print(f"Игра окончена! Съедено яблок: {game.score}")
            wait = True
            while wait:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT:
                        running = False
                        wait = False
                    elif e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                        game.reset()
                        current_dir = game.direction
                        direction_queue.clear()
                        wait = False
            if not running:
                break

    game.close()

if __name__ == "__main__":
    main()
