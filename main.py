
import math
import random
import sys
import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, QUIT, KEYDOWN, K_ESCAPE, K_SPACE
from OpenGL.GL import *
from OpenGL.GLU import *

# Blooming Particle Bouquet
# Procedural 3D point-cloud flowers, foliage, wrapping and a flying butterfly.

W, H = 1100, 760
random.seed(12)
np.random.seed(12)

def rgba_points(points, colors, sizes):
    return (np.asarray(points, dtype=np.float32),
            np.asarray(colors, dtype=np.float32),
            np.asarray(sizes, dtype=np.float32))

def add_flower(points, colors, sizes, center, scale=1.0, petal_count=7, phase=0.0):
    cx, cy, cz = center
    # Each petal is a curved, tapered 3D surface sampled as tiny points.
    palette = [
        (1.00, 0.42, 0.66), (1.00, 0.62, 0.77),
        (0.88, 0.27, 0.53), (1.00, 0.76, 0.84)
    ]
    for p in range(petal_count):
        angle0 = 2 * math.pi * p / petal_count + phase
        count = 390
        for _ in range(count):
            u = random.random()                 # outward length
            v = random.uniform(-1, 1)            # across petal
            width = math.sin(math.pi * u) ** 0.72
            radial = (0.10 + 0.82 * u) * scale
            lateral = v * 0.31 * width * scale
            angle = angle0 + lateral / max(radial, 0.08)
            x = cx + radial * math.cos(angle)
            y = cy + radial * math.sin(angle)
            # Petal cups upward near the edge, with a soft central ridge.
            z = cz + scale * (0.08 + 0.24*u*u - 0.12*abs(v) + 0.045*math.cos(v*math.pi))
            points.append((x, y, z))
            base = random.choice(palette)
            shade = random.uniform(0.78, 1.12)
            colors.append(tuple(min(1, c*shade) for c in base))
            sizes.append(random.uniform(2.0, 4.0))
    # Warm, textured flower centre.
    for _ in range(260):
        r = scale * 0.16 * math.sqrt(random.random())
        a = random.random() * math.tau
        points.append((cx + r*math.cos(a), cy + r*math.sin(a), cz + scale*0.10 + random.uniform(-.035,.035)))
        colors.append(random.choice([(1.0,.78,.35), (1.0,.88,.55), (.74,.42,.16)]))
        sizes.append(random.uniform(2.0, 3.8))

def add_stem(points, colors, sizes, start, end, n=220, color=(.20,.58,.30)):
    a, b = np.array(start), np.array(end)
    for i in range(n):
        t = random.random()
        p = a*(1-t) + b*t
        p += np.random.normal(0, .012, 3)
        points.append(p)
        colors.append(tuple(np.clip(np.array(color)*random.uniform(.75,1.2),0,1)))
        sizes.append(random.uniform(1.6,2.8))

def add_leaf(points, colors, sizes, origin, direction, length=.65):
    o = np.array(origin, dtype=float)
    d = np.array(direction, dtype=float)
    d = d / (np.linalg.norm(d) + 1e-9)
    side = np.array([-d[1], d[0], .18])
    side /= np.linalg.norm(side) + 1e-9
    for _ in range(260):
        t = random.random()
        across = (random.random()*2-1) * math.sin(math.pi*t) * .18
        p = o + d*length*t + side*across
        p[2] += .08*math.sin(math.pi*t)
        points.append(p)
        colors.append(random.choice([(.12,.42,.22),(.20,.62,.32),(.30,.70,.38)]))
        sizes.append(random.uniform(1.7,3.0))

def make_bouquet():
    pts, cols, siz = [], [], []
    # Bouquet flowers arranged in a domed cluster, with varied heights and sizes.
    flowers = [
        (-1.05,.10,1.05,.72), (-.55,.52,1.35,.78), (.12,.58,1.42,.80),
        (.78,.35,1.22,.76), (1.10,-.12,1.00,.70),
        (-.72,-.48,1.18,.76), (.05,-.45,1.28,.78), (.72,-.48,1.12,.73),
        (-.05,.02,1.72,.83)
    ]
    for idx,(x,y,z,s) in enumerate(flowers):
        add_flower(pts, cols, siz, (x,y,z), s, petal_count=7 if idx%2 else 6, phase=idx*.23)
        start=(x*.28, y*.22, -.85)
        add_stem(pts,cols,siz,start,(x*.82,y*.78,z-.12), color=(.17,.48,.26))
        add_leaf(pts,cols,siz,(x*.35,y*.28,-.35),(1 if x<0 else -1,.3,.18),.55)
    # Point-cloud tapered wrapping cone, widening upward.
    for _ in range(6200):
        t = random.random()
        a = random.random()*math.tau
        radius = .20 + .95*t
        z = -.95 - 1.85*t
        x = radius*math.cos(a)*.72
        y = radius*math.sin(a)*.52
        pts.append((x,y,z))
        glint = random.random()
        cols.append((.72+glint*.22, .30+glint*.22, .48+glint*.20))
        siz.append(random.uniform(1.5,2.7))
    # Paper rim and ribbon/bow around the bottom.
    for _ in range(1000):
        a=random.random()*math.tau
        r=1.13
        pts.append((r*.72*math.cos(a),r*.52*math.sin(a),-2.80+random.uniform(-.025,.025)))
        cols.append((1.0,.72,.82)); siz.append(2.5)
    for _ in range(900):
        a=random.random()*math.tau
        r=.28+random.random()*.16
        pts.append((r*math.cos(a),r*.65*math.sin(a),-2.93+random.uniform(-.04,.04)))
        cols.append((.96,.78,.86)); siz.append(2.3)
    return rgba_points(pts,cols,siz)

BOUQUET = make_bouquet()

def draw_cloud(data, point_scale=1.0, alpha=1.0):
    pts, cols, sizes = data
    glPointSize(2.2*point_scale)
    glBegin(GL_POINTS)
    for p,c,s in zip(pts,cols,sizes):
        glColor4f(float(c[0]),float(c[1]),float(c[2]),alpha)
        glVertex3f(float(p[0]),float(p[1]),float(p[2]))
    glEnd()

def butterfly_cloud(t):
    pts, cols, sizes = [], [], []
    # Orbit around the bouquet; gentle vertical loops.
    x = 1.75*math.cos(t*0.72)
    y = 1.55*math.sin(t*0.72)
    z = .55 + .62*math.sin(t*1.15)
    flap = math.sin(t*9.0)
    # Two blue wings made from sampled tapered ellipses.
    for side in (-1,1):
        for _ in range(620):
            u=random.random()
            v=random.uniform(-1,1)
            wing_len=.48*u
            wing_w=.28*math.sin(math.pi*u)*v
            # flap folds the wings around the body axis
            px = x + side*wing_len
            py = y + wing_w
            pz = z + .10*abs(v) + side*flap*.10*u
            pts.append((px,py,pz))
            shade=random.uniform(.72,1.15)
            cols.append((.20*shade,.52*shade,.98*shade))
            sizes.append(random.uniform(2.2,4.2))
    for i in range(90):
        q=i/90
        pts.append((x+random.uniform(-.018,.018),y,z-.20+q*.40))
        cols.append((.08,.10,.18)); sizes.append(3.0)
    return rgba_points(pts,cols,sizes)

def setup():
    pygame.init()
    pygame.display.set_caption("Blooming Particle Bouquet | press SPACE to pause")
    pygame.display.set_mode((W,H), DOUBLEBUF|OPENGL)
    glViewport(0,0,W,H)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(42, W/H, .1, 100.0)
    glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glEnable(GL_POINT_SMOOTH)
    glHint(GL_POINT_SMOOTH_HINT, GL_NICEST)
    glClearColor(.006,.008,.018,1)

def main():
    setup()
    clock=pygame.time.Clock()
    running=True
    paused=False
    elapsed=0.0
    while running:
        dt=clock.tick(60)/1000.0
        if not paused: elapsed += dt
        for event in pygame.event.get():
            if event.type==QUIT: running=False
            elif event.type==KEYDOWN:
                if event.key==K_ESCAPE: running=False
                elif event.key==K_SPACE: paused=not paused

        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        gluLookAt(0,-8.7,1.15, 0,0,-.15, 0,0,1)
        # Subtle floating motion and full bouquet rotation.
        glPushMatrix()
        glRotatef(math.sin(elapsed*.45)*4.0,1,0,0)
        glRotatef(elapsed*13.0,0,0,1)
        glTranslatef(0,0,math.sin(elapsed*1.2)*.035)
        # soft halo layers behind the bouquet
        glDisable(GL_DEPTH_TEST)
        for radius, alpha in [(2.55,.018),(2.15,.025),(1.75,.018)]:
            glPointSize(3)
            glBegin(GL_POINTS)
            for i in range(1800):
                a=random.random()*math.tau
                r=radius*math.sqrt(random.random())
                glColor4f(.30,.12,.28,alpha)
                glVertex3f(r*math.cos(a),r*math.sin(a),-.15)
            glEnd()
        glEnable(GL_DEPTH_TEST)
        draw_cloud(BOUQUET, 1.0, .95)
        glPopMatrix()

        # Butterfly flies independently around the bouquet.
        glPushMatrix()
        glRotatef(-elapsed*9.0,0,0,1)
        draw_cloud(butterfly_cloud(elapsed), 1.0, 1.0)
        glPopMatrix()

        pygame.display.flip()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
