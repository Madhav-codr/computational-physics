import numpy as np
import matplotlib.pyplot as plt

#problem modelling
a=110 #thermal diffusivity of copper at 25 degC (in mm^2/s)
l=50 #mm
time = 4 #seconds
nodes= 100

#initial condition
u = np.zeros(nodes) + 20 

#boundary conditions
u[0]=100
u[-1]=100

# dt<=0.5*dx^2/a  #derived from stability analysis of finite difference scheme

dx= l/(nodes-1)     # for n elements, there are n+1 nodes
                    # i.e. nodes = dx/l + 1
dt=0.5* dx**2 /a
t_nodes=int(time/dt) +1

# $$T_{i,t+1} = T_{i,t} + \alpha \frac{\delta T}{h^2} (T_{i+1,t} -2T_{i,t} +T_{i-1,t})$$

#visualization
fig, axis = plt.subplots()

pcm = axis.pcolormesh([u], cmap=plt.cm.jet, vmin=0, vmax=100)
plt.colorbar(pcm, ax=axis)
axis.set_ylim([-2, 3])

plt.pause(10)    #for recording

counter = 0
while counter < time :
    w = u.copy()
    for i in range(1, nodes - 1):
        u[i] = dt * a * (w[i - 1] - 2 * w[i] + w[i + 1]) / dx ** 2 + w[i]
    counter += dt
    print("t: {:.3f} [s], Average temperature: {:.2f} Celcius".format(counter, np.average(u)))

    #Updating the plot
    pcm.set_array([u])
    axis.set_title("Distribution at t: {:.3f} [s].".format(counter))
    plt.pause(0.01)
    # plt.show()

plt.show()