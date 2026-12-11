import numpy as np
import matplotlib.pyplot as plt

#problem modelling
a = 110 #thermal diffusivity of copper at 25 degC (in mm^2/s)
length = 50 #mm
time = 4 #seconds
nodes = 100

dx = length / (nodes-1)
dy = length / (nodes-1)
dt = min(dx**2/(4*a),dy**2/(4*a))
t_nodes = int(time/dt) + 1

u = np.zeros((nodes, nodes)) + 20 #initial condition

#boundary conditions 
u[0, :] = 100
u[-1, :] = 100

#visualizing
fig, axis = plt.subplots()
pcm = axis.pcolormesh(u, cmap=plt.cm.jet, vmin=0, vmax=100)
plt.colorbar(pcm, ax=axis)

plt.pause(5) #for recording

counter = 0
while counter < time :
    w = u.copy()
    for i in range(1, nodes - 1):
        for j in range(1, nodes - 1):
            dd_ux = (w[i-1, j] - 2*w[i, j] + w[i+1, j])/dx**2
            dd_uy = (w[i, j-1] - 2*w[i, j] + w[i, j+1])/dy**2
            u[i, j] = dt * a * (dd_ux + dd_uy) + w[i, j]
    counter += dt
    print("t: {:.3f} [s], Average temperature: {:.2f} Celcius".format(counter, np.average(u)))

    pcm.set_array(u)
    axis.set_title("Distribution at t: {:.3f} [s].".format(counter))
    plt.pause(0.001)

plt.show()