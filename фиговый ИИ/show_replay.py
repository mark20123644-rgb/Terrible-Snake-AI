import pygame, pickle, os, time

pygame.init()
screen = pygame.display.set_mode((800,600))
pygame.display.set_caption("Replay - Змейка")
font = pygame.font.Font(None,26)
clock = pygame.time.Clock()

while True:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            pygame.quit()
            exit()
    
    if os.path.exists("/tmp/snake_replay.pkl"):
        try:
            with open("/tmp/snake_replay.pkl","rb") as f:
                frames = pickle.load(f)
            for snake,apple,score,gw,gh in frames[::2]:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT:
                        pygame.quit()
                        exit()
                cell=min(800//gw,600//gh)
                screen.fill((0,0,0))
                for i,seg in enumerate(snake):
                    x,y=seg[0]*cell,seg[1]*cell
                    c=(0,255,0) if i==0 else (0,180,0)
                    pygame.draw.rect(screen,c,(x,y,cell-1,cell-1))
                ax,ay=apple
                pygame.draw.rect(screen,(255,0,0),(ax*cell,ay*cell,cell-1,cell-1))
                t=font.render(f"Apples:{score} Field:{gw}x{gh}",True,(255,255,255))
                screen.blit(t,(10,10))
                pygame.display.flip()
                clock.tick(15)
        except:
            pass
    else:
        screen.fill((0,0,0))
        t=font.render("Waiting for replay...",True,(255,255,255))
        screen.blit(t,(300,280))
        pygame.display.flip()
        clock.tick(5)
