import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import os
import time

# Parameters
L = 1.0
T = 5
N = 50
M = 50000
alpha = 0.05
dx = L / N
dt = T / M
x = np.linspace(0, L, N+1)

u = np.zeros((M+1, N+1))

r = (alpha*dt)/(dx**2)
print(r)
assert r <= 0.5, "Stability condition violated! Decrease dt or increase dx."

# Initial condition
u[0, :] = np.sin(np.pi * x / L) * 50 + 20

# Apply Dirichlet boundary conditions
for n in range(M):
    u[n+1, 0] = 20
    u[n+1, N] = 20
                                                                   
# Implicit scheme using Jacobi iteration
tol = 1
max_iter = 50

for n in range(M):
    u[n+1, 0] = 20
    u[n+1, N] = 20
    
    u[n+1, 1:N] = u[n, 1:N]

    u_old = np.copy(u[n+1, :])
    u_new = np.copy(u[n+1, :])
    
    for iter in range(max_iter):
        for i in range(1, N):
            u[n+1, i] = u[n, i] + alpha * dt /dx**2 * (u[n, i+1] - 2*u[n, i] + u[n, i-1])
        
        error = np.max(np.abs(u_new - u_old))
        if error < tol:
            break
            
        u_old = np.copy(u_new)
    
    u[n+1, :] = u_new[:]
    
    if n % 100 == 0:
        print(f"Time step {n}/{M} completed ({n/M*100:.1f}%)")
	
# 1D line plot animation
plt.close('all')

fig1 = plt.figure(figsize=(10, 6))
ax1 = plt.gca()

line, = ax1.plot(x, u[0, :])
time_text1 = ax1.text(0.02, 0.95, '', transform=ax1.transAxes)

ax1.set_xlim(0, L)
ax1.set_ylim(0, 80)
ax1.set_xlabel('Position (m)')
ax1.set_ylabel('Temperature (°C)')
ax1.set_title('Heat Equation Solution with Dirichlet Boundaries (1D Rod) HB2143')
ax1.grid(True)

def update_line(frame):
    n = frame * (M // 200)
    line.set_ydata(u[n, :])
    time_text1.set_text(f't = {n*dt:.2f} s')
    return line, time_text1

anim1 = FuncAnimation(
    fig1, 
    update_line,
    frames=200,
    interval=50,
    blit=True,
    repeat=True
)

if os.path.exists('heat_equation.gif'):
    try:
        os.remove('heat_equation.gif')
    except Exception as e:
        print(f"Warning: Could not remove existing heat_equation.gif file: {e}")

writer1 = PillowWriter(fps=20)
anim1.save('heat_equation.gif', writer=writer1)

# 2D heatmap animation
fig2, ax2 = plt.subplots(figsize=(12, 4))

rod_thickness = 20
rod_2d = np.tile(u[0, :], (rod_thickness, 1))

im = ax2.imshow(rod_2d, 
               aspect='auto',
               extent=[0, L, -0.1, 0.1],
               cmap='inferno',
               vmin=20, vmax=70)

cbar = plt.colorbar(im)
cbar.set_label('Temperature (°C)', size=14)

ax2.set_xlabel('Position (m)', size=14)
ax2.set_title('Heat Equation Solution: Temperature Distribution in Rod HB2143', size=16, pad=20)
ax2.set_yticks([])

time_text2 = ax2.text(0.02, 0.95, '', transform=ax2.transAxes, fontsize=12, color='white')

def update_heatmap(frame):
    n = frame * (M // 200)
    
    rod_2d = np.tile(u[n, :], (rod_thickness, 1))
    im.set_array(rod_2d)
    
    time_text2.set_text(f't = {n*dt:.2f} s')
    
    return im, time_text2

anim2 = FuncAnimation(
    fig2,
    update_heatmap,
    frames=200,
    interval=50,
    blit=True,
    repeat=True
)

if os.path.exists('heat_equation_rod.gif'):
    try:
        os.remove('heat_equation_rod.gif')
    except Exception as e:
        print(f"Warning: Could not remove existing heat_equation_rod.gif file: {e}")
        
writer2 = PillowWriter(fps=20)
anim2.save('heat_equation_rod.gif', writer=writer2, dpi=150)

# Open the generated files
if os.path.exists('heat_equation.gif') and os.path.getsize('heat_equation.gif') > 0:
    os.startfile('heat_equation.gif')
else:
    print("Error: heat_equation.gif not found or empty")

time.sleep(0.5)

if os.path.exists('heat_equation_rod.gif') and os.path.getsize('heat_equation_rod.gif') > 0:
    os.startfile('heat_equation_rod.gif')
else:
    print("Error: heat_equation_rod.gif not found or empty")

print("Animation files should now be open in your default GIF viewer")
