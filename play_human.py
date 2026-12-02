import pygame
from snake_game import SnakeGame
from collections import deque
from PIL import Image
import numpy as np
import os

def main():
    pygame.init()
    game = SnakeGame(start_size=20, max_size=200, speed=8)
    game.set_labels("РУЧНОЕ УПРАВЛЕНИЕ", "WASD / ЦФЫВ (русская)")
    game.reset()
    clock = pygame.time.Clock()
    
    direction_queue = deque()
    current_dir = game.direction

    running = True
    while running:
        s = game.reset()
        d = False
        frames = []  # все кадры с 0 яблок
        
        while not d:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    d = True
                    break
                elif event.type == pygame.KEYDOWN:
                    new_dir = None
                    if event.key == pygame.K_w:
                        new_dir = (0, -1)
                    elif event.key == pygame.K_s:
                        new_dir = (0, 1)
                    elif event.key == pygame.K_a:
                        new_dir = (-1, 0)
                    elif event.key == pygame.K_d:
                        new_dir = (1, 0)
                    elif event.unicode == 'ц':
                        new_dir = (0, -1)
                    elif event.unicode == 'ы':
                        new_dir = (0, 1)
                    elif event.unicode == 'ф':
                        new_dir = (-1, 0)
                    elif event.unicode == 'в':
                        new_dir = (1, 0)
                    
                    if new_dir is not None:
                        if new_dir != (-current_dir[0], -current_dir[1]):
                            direction_queue.append(new_dir)
            
            if not running:
                break
            
            if direction_queue:
                next_dir = direction_queue.popleft()
                if next_dir != (-current_dir[0], -current_dir[1]):
                    current_dir = next_dir
                    game.direction = current_dir
            
            head_x, head_y = game.snake[0]
            new_head = (head_x + game.direction[0], head_y + game.direction[1])
            
            if (new_head[0] < 0 or new_head[0] >= game.grid_width or
                new_head[1] < 0 or new_head[1] >= game.grid_height or
                new_head in game.snake):
                d = True
            else:
                game.snake.insert(0, new_head)
                if new_head == game.apple:
                    game.score += 1
                    game._expand_field()
                    game._place_apple()
                    game.steps_since_apple = 0
                else:
                    game.snake.pop()
            
            # ---- Отрисовка с рамкой ----
            cell = game.cell_size
            head_x, head_y = game.snake[0]
            view_w, view_h = 800 // cell, 600 // cell
            cam_x = max(0, min(head_x - view_w//2, game.grid_width - view_w))
            cam_y = max(0, min(head_y - view_h//2, game.grid_height - view_h))
            game.screen.fill((0, 0, 0))
            for i, seg in enumerate(game.snake):
                x = (seg[0] - cam_x) * cell
                y = (seg[1] - cam_y) * cell
                if 0 <= x < 800 and 0 <= y < 600:
                    color = (0, 255, 0) if i == 0 else (0, 200, 0)
                    pygame.draw.rect(game.screen, color, (x, y, cell-1, cell-1))
            ax = (game.apple[0] - cam_x) * cell
            ay = (game.apple[1] - cam_y) * cell
            if 0 <= ax < 800 and 0 <= ay < 600:
                pygame.draw.rect(game.screen, (255, 0, 0), (ax, ay, cell-1, cell-1))
            font = game.font
            score_text = font.render(f"Apples: {game.score}  Field: {game.grid_width}x{game.grid_height}", True, (255, 255, 255))
            game.screen.blit(score_text, (10, 10))
            if game.info_label:
                info_text = font.render(game.info_label, True, (255, 255, 0))
                game.screen.blit(info_text, (10, 35))
            # Синяя рамка
            left = -cam_x * cell
            top = -cam_y * cell
            right = (game.grid_width - cam_x) * cell
            bottom = (game.grid_height - cam_y) * cell
            pygame.draw.rect(game.screen, (0, 100, 255), (left, top, right-left, bottom-top), 3)
            pygame.display.flip()
            clock.tick(game.speed)
            
            # ---- Запись ВСЕХ кадров (с 0 яблок) ----
            surf = pygame.surfarray.array3d(game.screen)
            surf = np.transpose(surf, (1, 0, 2))
            img = Image.fromarray(surf, 'RGB')
            frames.append(img)
        
        if not running:
            break
        
        print(f"Игра окончена! Съедено яблок: {game.score}")
        
        # Сохраняем GIF всегда
        if len(frames) > 0:
            gif_dir = "play_gifs"
            os.makedirs(gif_dir, exist_ok=True)
            gif_path = os.path.join(gif_dir, f"human_{game.score}.gif")
            frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=100, loop=0)
            print(f"🎬 GIF сохранён: {gif_path}")
        else:
            print("⚠️ Нет кадров для сохранения")
        
        print("Нажмите пробел для перезапуска...")
        wait = True
        while wait:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                    wait = False
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                    wait = False
                    break
    game.close()

if __name__ == "__main__":
    main()
