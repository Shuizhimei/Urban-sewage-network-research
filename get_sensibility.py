import pickle
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pandas as pd
import argparse

# Filter the plans with coverage > 50%
# Find the pareto front for coverage & resolution
def pareto_fronts(final_solution):
    sensor_costs=[]
    coverages=[] 
    search_costs=[]

    for plan in final_solution:
        sensor_costs.append(int(plan[0]))
        coverages.append(-plan[1])
        search_costs.append(plan[2])

        Xs = np.asarray(search_costs)
        Ys = np.asarray(coverages)
        Zs = np.asarray(sensor_costs)
    
        sorted_indices = np.lexsort((Ys, Xs))
        Xs = Xs[sorted_indices]
        Ys = Ys[sorted_indices]
        Zs = Zs[sorted_indices]
    
        pareto_X = [Xs[0]]
        pareto_Y = [Ys[0]]
        pareto_Z = [Zs[0]]
    
        for i in range(1, len(Xs)):
            if Ys[i] > pareto_Y[-1]:  
                pareto_X.append(Xs[i])
                pareto_Y.append(Ys[i])
                pareto_Z.append(Zs[i])
    return np.array(pareto_X), np.array(pareto_Y), np.array(pareto_Z), coverages, search_costs

def get_sensibility(path, size, iter):
    import pickle
    import numpy as np

    origin = open(path, 'rb')
    data = pickle.load(origin)[iter-1] 

    if size % 2 == 0:
        threshold = size // 2
    else:
        threshold = size // 2 + 1
    
    filter = [array for array in data if array[1] <= -threshold]
    pareto_x, pareto_y, pareto_z, coverages, search_costs = pareto_fronts(filter)
    pareto_y = pareto_y / size
    coverages = np.array(coverages) / size

    pareto_ratio = pareto_y / pareto_x
    pareto_ratio_max = np.max(pareto_ratio)

    max_index = np.argmax(pareto_ratio)
    max_coverage = coverages[max_index]
    max_search_cost = search_costs[max_index]

    fit_x = pareto_x[:max_index + 1]
    fit_y = pareto_y[:max_index + 1]

    #print(f"Max Ratio: {pareto_ratio_max}, Coverage: {max_coverage}, Search Cost: {max_search_cost}")
    
    return pareto_x, pareto_y, coverages, search_costs, fit_x, fit_y, max_index

if __name__=='__main__': 

    parser = argparse.ArgumentParser(usage="it's usage tip.", description="help info.")

    # add params
    parser.add_argument("--region",type=str,default="ST",help="The region of the data")
    parser.add_argument("--iter", type=int, default=10000,  help="the iteration number")
    parser.add_argument("--sensor_num", type=int, default=120,  help="the sensor number")
    parser.add_argument("--netdir",type=str,default="TESTOUTPUT/real_life_case_nsga_no_dup/",help="The directory of optimization results")  
    
    args = parser.parse_args() 

    region=args.region
    gen_num=args.iter
    sensor_num=args.sensor_num
    network_dir=args.netdir

    path = network_dir+region+'/gen_'+str(gen_num)+'_mp0.10_cp0.80_up'+str(sensor_num)+'_low'+str(sensor_num)+'_cc0/0/solution.pkl'

    graph_file = 'DATA/real_life_case_network/'+region+'_prepared/pipe_'+region+'_clean_relabel.pkl'
    graph_data=open(graph_file,'rb')
    graph=pickle.load(graph_data)
    size=graph.number_of_nodes()

    pareto_x, pareto_y, coverages, search_costs, fit_x, fit_y, max_index = get_sensibility(path, size, gen_num)

    def log_func(x, a, b):
        return a *np.exp(b*x)

    params, covariance = curve_fit(log_func, fit_x, fit_y)
    x_smooth = np.linspace(fit_x.min(), fit_x.max(), 500)
    y_smooth = log_func(x_smooth, *params)

    plt.figure(figsize=(8, 6))
    plt.scatter(search_costs, coverages, color='blue', marker='o', s=8, alpha=0.7)

    # max ratio point
    plt.scatter(search_costs[max_index], coverages[max_index], color="black", label="Max Ratio Point", edgecolors="black", s=40)

    # Fitted Pareto front
    plt.plot(x_smooth, y_smooth, color='red', linestyle='-', label='Fitted Pareto Front')
    plt.xlabel('resolution')
    plt.ylabel('coverage')
    plt.legend()
    plt.savefig('Temp/'+region+'_pareto.pdf', bbox_inches='tight')
    #plt.show()

    #print(f"Fitted equation: y = {params[0]:.4f} * exp({params[1]:.4f}*x)")
    print(f"Sensibility: {params[1]:.4f}")