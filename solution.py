import os
import re
import sys
import glob
from collections import deque

import cv2
import numpy as np

N = 40            
CELL = 20        
IMG_SIZE = N * CELL   
MOD = 10 ** 9 + 7

RED_MIN = 150
GB_MAX = 100

WALL_FRACTION_THRESHOLD = 0.5


def natural_key(path):
    """Sort filenames like maze_2.png before maze_10.png."""
    nums = re.findall(r"\d+", os.path.basename(path))
    return [int(n) for n in nums] if nums else [os.path.basename(path)]


def load_wall_grid(image_path):
    """
    Read a maze image and return a 40x40 boolean numpy array where
    True = wall cell, False = open/path cell. Returns None if the image
    could not be read (corrupt file, etc).
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
       
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    b = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    r = img[:, :, 2].astype(np.int16)

    wall_mask = (r > RED_MIN) & (g < GB_MAX) & (b < GB_MAX)

    grid = np.zeros((N, N), dtype=bool)
    for row in range(N):
        y0, y1 = row * CELL, (row + 1) * CELL
        for col in range(N):
            x0, x1 = col * CELL, (col + 1) * CELL
            block = wall_mask[y0:y1, x0:x1]
            grid[row, col] = block.mean() > WALL_FRACTION_THRESHOLD

    return grid


def bfs_shortest_path(grid):
    """
    Standard 4-directional BFS over the open cells of the grid.
    Returns the list of (row, col) cells on the shortest path from
    (0, 0) to (N-1, N-1), inclusive of both endpoints, or None if there
    is no path (or the start/end cell is itself a wall).
    """
    if grid[0, 0] or grid[N - 1, N - 1]:
        return None

    visited = np.zeros((N, N), dtype=bool)
    prev = {}
    visited[0, 0] = True
    q = deque([(0, 0)])

    target = (N - 1, N - 1)
    while q:
        r, c = q.popleft()
        if (r, c) == target:
            break
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < N and 0 <= nc < N and not visited[nr, nc] and not grid[nr, nc]:
                visited[nr, nc] = True
                prev[(nr, nc)] = (r, c)
                q.append((nr, nc))

    if not visited[target[0], target[1]]:
        return None

    path = [target]
    while path[-1] != (0, 0):
        path.append(prev[path[-1]])
    path.reverse()
    return path


def render_clean_maze(grid):
    """Build a clean (noise-free) 800x800 BGR image: white background,
    solid red wall blocks."""
    img = np.full((IMG_SIZE, IMG_SIZE, 3), 255, dtype=np.uint8)
    for r in range(N):
        for c in range(N):
            if grid[r, c]:
                y0, y1 = r * CELL, (r + 1) * CELL
                x0, x1 = c * CELL, (c + 1) * CELL
                img[y0:y1, x0:x1] = (0, 0, 255)  
    return img


def render_solution_image(grid, path):
    """Render the final answer image for one maze: clean maze with the
    shortest path drawn in green on top of the open cells it passes
    through."""
    img = render_clean_maze(grid)
    if path:
        for (r, c) in path:
            y0, y1 = r * CELL, (r + 1) * CELL
            x0, x1 = c * CELL, (c + 1) * CELL
            img[y0:y1, x0:x1] = (0, 255, 0) 
    return img


def render_impossible_image():
    """Render the blue 'no solution' card for unsolvable mazes."""
    img = np.full((IMG_SIZE, IMG_SIZE, 3), (255, 0, 0), dtype=np.uint8)  # BGR blue
    text = "IMPOSSIBLE, LACHURE SIR TRICKED ME"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.9, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    while tw > IMG_SIZE - 40 and scale > 0.3:
        scale -= 0.05
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (IMG_SIZE - tw) // 2
    y = (IMG_SIZE + th) // 2
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return img


def main():
    mazes_dir = sys.argv[1] if len(sys.argv) > 1 else "mazes"
    answers_dir = sys.argv[2] if len(sys.argv) > 2 else "answers"
    os.makedirs(answers_dir, exist_ok=True)

    maze_files = sorted(glob.glob(os.path.join(mazes_dir, "*.png")), key=natural_key)
    if not maze_files:
        print(f"No .png files found in '{mazes_dir}'.")
        sys.exit(1)

    product = 1
    solved_count = 0
    impossible_count = 0
    unreadable = []

    for path in maze_files:
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(answers_dir, f"{name}_solved.png")

        grid = load_wall_grid(path)
        if grid is None:
            unreadable.append(path)
            continue

        shortest_path = bfs_shortest_path(grid)

        if shortest_path is None:
            impossible_count += 1
            cv2.imwrite(out_path, render_impossible_image())
            print(f"{name}: IMPOSSIBLE")
        else:
            length = len(shortest_path)
            product = (product * length) % MOD
            solved_count += 1
            cv2.imwrite(out_path, render_solution_image(grid, shortest_path))
            print(f"{name}: {length} cells")

    print("-" * 40)
    print(f"Solved mazes:     {solved_count}")
    print(f"Impossible mazes: {impossible_count}")
    if unreadable:
        print(f"Unreadable files (skipped): {len(unreadable)}")
        for u in unreadable:
            print(f"  - {u}")
    print(f"FINAL PASSWORD (product mod 1e9+7): {product}")

    with open("password.txt", "w") as f:
        f.write(str(product))


if __name__ == "__main__":
    main()