from snake_game import SnakeGame
from agent import DQNAgent
import numpy as np
import time
import pygame
from datetime import datetime
import random
import torch
import os
from PIL import Image  # Добавлено для GIF

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

def log(msg, lf):
    t = datetime.now().strftime("%H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)
    if lf:
        with open(lf, "a") as f:
            f.write(line + "\n")

def watch_game(agent, ep, target, lf, speed=8):
    game = SnakeGame(start_size=15, max_size=200, speed=speed)
    game.set_labels(ep, target)
    s = game.reset()
    d = False
    st = 0
    while not d:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                game.close()
                return
        a = agent.get_action(s, training=False)
        s, _, d = game.step(a)
        st += 1
        game.render()
    log(f"  Игра: {game.score} яблок за {st} шагов", lf)
    game.close()

def train():
    print("="*50)
    print("РЕЖИМЫ ОБУЧЕНИЯ:")
    print("  1 - Сильный ИИ (больше нейронов, дольше обучение)")
    print("  2 - Слабый ИИ (мало нейронов, быстро, экстрим)")
    print("  3 - Обычный (как раньше)")
    mode = input("Режим (1/2/3): ").strip()
    
    if mode == "1":
        hidden = 256
        lr = 0.0003
        gamma = 0.99
        eps_decay = 0.999
        label = "СИЛЬНЫЙ"
    elif mode == "2":
        hidden = 32
        lr = 0.002
        gamma = 0.9
        eps_decay = 0.99
        label = "СЛАБЫЙ"
    else:
        hidden = 128
        lr = 0.001
        gamma = 0.95
        eps_decay = 0.997
        label = "ОБЫЧНЫЙ"
    
    eps = int(input("Эпизодов: "))
    speed = int(input("Скорость показа (10-медленно, 50-быстро, 500-мгновенно): "))
    
    seed = random.randint(0, 999999)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    folder = os.path.join(LOG_DIR, datetime.now().strftime("%Y-%m-%d_%H-%M"))
    os.makedirs(folder, exist_ok=True)
    lf = os.path.join(folder, f"seed{seed}_{label}.txt")
    
    log(f"Seed: {seed} | Режим: {label} | Нейронов: {hidden} | Эпизодов: {eps}", lf)
    
    game = SnakeGame(start_size=15, max_size=200, speed=speed)
    agent = DQNAgent(lr=lr, gamma=gamma, epsilon_decay=eps_decay)
    agent.policy_net = type(agent.policy_net)(hidden_size=hidden).to(agent.device)
    agent.target_net = type(agent.target_net)(hidden_size=hidden).to(agent.device)
    agent.target_net.load_state_dict(agent.policy_net.state_dict())
    agent.optimizer = torch.optim.Adam(agent.policy_net.parameters(), lr=lr)
    
    scores = []
    best = 0
    t0 = time.time()
    
    # Для GIF-записи
    best_frames = []
    best_score_so_far = 0
    
    for ep in range(eps):
        game.set_labels(ep+1, f"{label} | Best: {best}")
        s = game.reset()
        d = False
        # Сбрасываем кадры для каждого эпизода
        frames = []
        
        while not d:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    game.close()
                    return
            a = agent.get_action(s)
            ns, r, d = game.step(a)
            agent.remember(s, a, r, ns, d)
            s = ns
            agent.train()
            if speed <= 50:
                game.render()
                # Сохраняем кадр, если игра перспективная (съедаем >5 яблок)
                if game.score >= best_score_so_far and game.score >= 5:
                    pygame.image.save(game.screen, "temp_frame.png")
                    img = Image.open("temp_frame.png")
                    frames.append(img)
        
        scores.append(game.score)
        if game.score > best:
            best = game.score
            agent.save(os.path.join(folder, f"model_seed{seed}_{label}.pth"))
            log(f"🏆 {best} яблок! (эп {ep+1})", lf)
            
            # Сохраняем GIF, если рекорд >= 5 яблок
            if best >= 5 and len(frames) > 0:
                gif_path = os.path.join(folder, f"best_{best}_ep{ep+1}.gif")
                frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=100, loop=0)
                log(f"🎬 GIF сохранён: {gif_path}", lf)
                best_score_so_far = best
                frames = []  # очищаем после сохранения
        
        if (ep+1) % max(1, eps//10) == 0:
            elapsed = time.time()-t0
            avg = np.mean(scores[-50:]) if len(scores)>=50 else np.mean(scores)
            log(f"Эп {ep+1}/{eps} | Сред: {avg:.1f} | Рекорд: {best} | {elapsed:.0f}с", lf)
    
    tt = time.time()-t0
    log(f"ГОТОВО! Режим: {label} | Рекорд: {best} | {tt:.0f}с", lf)
    game.close()

if __name__ == "__main__":
    train()
