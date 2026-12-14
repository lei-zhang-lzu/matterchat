from dscribe.descriptors import SOAP
from dscribe.kernels import AverageKernel
from ase.build import molecule
import pickle
from pymatgen.io.ase import AseAtomsAdaptor
from sklearn.decomposition import PCA
from dscribe.kernels import REMatchKernel
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import plotly.io as pio


import matplotlib.pyplot as plt
coolwarm = plt.get_cmap('coolwarm')
coolwarm_colors = [coolwarm(i) for i in range(coolwarm.N)]
coolwarm_colors_plotly = ["rgb({}, {}, {})".format(int(r*255), int(g*255), int(b*255)) for r, g, b, _ in coolwarm_colors]

import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import plotly.io as pio

data_dir = './data_sample/'
out_path = './output_dir/'
with open(data_dir + 'C_Si_SiC_new_similarity_hull.pickle', "rb") as infile:
    data =pickle.load(infile)


dim1_values = [entry['Dim1'] for entry in data.values()]
dim2_values = [entry['Dim2'] for entry in data.values()]
rbf_sim = [entry['rbf_sim'] for entry in data.values()]
linear_sim = [entry['linear_sim'] for entry in data.values()]
match_sim = [entry['match_sim'] for entry in data.values()]
energies = [entry['formation_energy'] for entry in data.values()]
hulls = [entry['energy_hull'] for entry in data.values()]
mp_ids = [entry for entry in data.keys()]
text_des = [entry['description'] for entry in data.values()]

class_info = []
for key in data:
    if data[key]["Label1"]== "C":
        class_info.append("C")
    elif data[key]["Label1"]== "Si":
        class_info.append("Si")
    elif data[key]["Label1"]== "SiC":
            class_info.append("SiC")
    else:
        class_info.append("Si<sub>x</sub>C<sub>y</sub>")

hover_text = [f"{desc}<br>{mp_id}" for desc, mp_id in zip(text_des, mp_ids)]

symbol_map = {
    'C': 'triangle-up',    # You can replace 'Class1' with your actual class names/values
    'Si': 'circle',
    'SiC': 'cross',
    'Si<sub>x</sub>C<sub>y</sub>': 'square'
}


fig = px.scatter(
    #data_frame=data,
    x=dim1_values,
    y=dim2_values,
    #opacity=0.5,
    symbol=class_info, 
    symbol_map=symbol_map,
    color= match_sim, #linear_sim,#match_sim, #match_sim,
    hover_name=hover_text,
    color_continuous_scale= coolwarm_colors_plotly, #px.colors.sequential.Plasma_r, #px.colors.sequential.RdBu, #px.colors.sequential.RdBu,
    range_color=[0.4, 1]
    #color_continuous_scale=coolwarm_colors_plotly,
    # marginal_y='histogram',
    # marginal_x='histogram',
    # custom_data=["error", "atom", "mag", "group"]
    #marker_size = 10,
)

fig.update_traces(marker=dict(size=7)) 
#fig.update_traces(marker=dict(size=5)) 
fig.update_layout(
    autosize=False,
    width=900,
    height=800,
    font=dict(size=24, family="Times New Roman"),
    plot_bgcolor='rgba(0,0,0,0)',  # Set plot background to transparent
    paper_bgcolor='rgba(0,0,0,0)',  # Set paper background to transparent
    #margin=dict(l=20, r=20, t=20, b=20)
    xaxis=dict(
        title='UMAP0',
        #range=(-7, -6.1),
        #range = (-0.5, 1),
        showgrid=False,
        zeroline=False,
        #zerolinewidth=2,
        #zerolinecolor='black',
        showline=True,
        linewidth=2,
        linecolor='black',
        mirror=True,
        ticks='outside',
        tickfont=dict(size=24),
        tickmode='linear',   # Ensure evenly spaced ticks
        dtick=5,             # Set the x-axis tick interval (for example, every 2 units)
    ),
    
    yaxis=dict(
        title='UMAP1',
        #range = (3.5, 5.0),
        #range=(-1.5, -0.6),
        showgrid=False,
        zeroline=False,
        # zerolinewidth=2,
        # zerolinecolor='black',
        showline=True,
        linewidth=2,
        linecolor='black',
        mirror=True,
        ticks='outside',
        tickfont=dict(size=24),
        tickmode='linear',   # Ensure evenly spaced ticks
        dtick=5,             # Set the x-axis tick interval (for example, every 2 units)
    ),
    coloraxis_colorbar=dict(
        title="Structure<br>Similarity"   # Set the title of the color bar here
    ),

    legend=dict(
        x=0.01,                # Set x position (1 means far right)
        y=0.88,              # Set y position (0.5 means center vertically)
        xanchor="left",     # Adjust the horizontal anchor ("left", "center", "right")
        yanchor="middle",   # Adjust the vertical anchor ("top", "middle", "bottom")
        title_text= "Materials",# Title of the legend (optional)
        orientation="v",     # Orientation of the legend ("v" for vertical, "h" for horizontal)
        font=dict(
            size=24),
        itemsizing="constant" 
    
    )

)

fig.write_image(out_path + 'detection_sim.png', scale=3)
