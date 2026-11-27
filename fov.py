import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Sensor FoV", layout="wide")
st.title("Sensor FoV")

max_range = 4.0
d_perp = 0.89
initial_tilt_deg = 15.0
initial_d = 2.0

hfov1_deg = 45.0
vfov1_deg = 45.0
half_hfov1_rad = np.radians(hfov1_deg / 2.0)
half_vfov1_rad = np.radians(vfov1_deg / 2.0)

hfov2_deg = 37.9
vfov2_deg = 62.8
half_hfov2_rad = np.radians(hfov2_deg / 2.0)
half_vfov2_rad = np.radians(vfov2_deg / 2.0)

col_ctrl, col_plot = st.columns([1, 3])
with col_ctrl:
    tilt_deg = st.slider("Tilt Angle (°)", 0.0, 60.0, value=initial_tilt_deg, step=1.0)
    d = st.slider("Object Distance (m)", 0.1, max_range, value=initial_d, step=0.05)


def compute_geometries(tilt_deg, d):
    tilt_rad = np.radians(tilt_deg)
    cos_t = np.cos(tilt_rad)
    sin_t = np.sin(tilt_rad)
    sensor_height = d_perp * cos_t
    ground_intersection_x = d_perp * sin_t

    r1 = np.linspace(0, max_range, 30)
    theta1 = np.linspace(0, 2 * np.pi, 30)
    R1, Theta1 = np.meshgrid(r1, theta1)

    X_loc1 = R1
    Y_loc1 = R1 * np.tan(half_hfov1_rad) * np.cos(Theta1)
    Z_loc1 = R1 * np.tan(half_vfov1_rad) * np.sin(Theta1)

    X1 = X_loc1 * cos_t - Z_loc1 * sin_t
    Y1 = Y_loc1
    Z1 = (X_loc1 * sin_t + Z_loc1 * cos_t) + sensor_height

    theta_rim1 = np.linspace(0, 2 * np.pi, 100)
    x_rim_loc1 = np.full_like(theta_rim1, max_range)
    y_rim_loc1 = max_range * np.tan(half_hfov1_rad) * np.cos(theta_rim1)
    z_rim_loc1 = max_range * np.tan(half_vfov1_rad) * np.sin(theta_rim1)

    x_rim1 = x_rim_loc1 * cos_t - z_rim_loc1 * sin_t
    y_rim1 = y_rim_loc1
    z_rim1 = (x_rim_loc1 * sin_t + z_rim_loc1 * cos_t) + sensor_height

    theta_vals1 = np.linspace(0, 2 * np.pi, 300)
    denom1 = cos_t - np.tan(half_vfov1_rad) * sin_t * np.sin(theta_vals1)
    valid1 = denom1 > 1e-4
    r_vals1 = np.zeros_like(theta_vals1)
    r_vals1[valid1] = d / denom1[valid1]

    mask1 = valid1 & (r_vals1 >= 0) & (r_vals1 <= max_range)
    if np.any(mask1):
        r_sub1 = r_vals1[mask1]
        th_sub1 = theta_vals1[mask1]
        y_int1 = r_sub1 * np.tan(half_hfov1_rad) * np.cos(th_sub1)
        z_int1 = (r_sub1 * sin_t + (r_sub1 * np.tan(half_vfov1_rad) * np.sin(th_sub1)) * cos_t) + sensor_height
        x_int1 = np.full_like(y_int1, d)
    else:
        x_int1, y_int1, z_int1 = np.array([]), np.array([]), np.array([])

    tan_h2 = np.tan(half_hfov2_rad)
    tan_v2 = np.tan(half_vfov2_rad)

    r2 = np.linspace(0, max_range, 30)
    s2 = np.linspace(0, 4, 80)
    R2, S2 = np.meshgrid(r2, s2)

    yf2 = np.zeros_like(S2)
    zf2 = np.zeros_like(S2)

    m1 = S2 <= 1.0
    m2 = (S2 > 1.0) & (S2 <= 2.0)
    m3 = (S2 > 2.0) & (S2 <= 3.0)
    m4 = S2 > 3.0

    yf2[m1] = -tan_h2 + 2 * tan_h2 * S2[m1]
    zf2[m1] = tan_v2
    yf2[m2] = tan_h2
    zf2[m2] = tan_v2 - 2 * tan_v2 * (S2[m2] - 1.0)
    yf2[m3] = tan_h2 - 2 * tan_h2 * (S2[m3] - 2.0)
    zf2[m3] = -tan_v2
    yf2[m4] = -tan_h2
    zf2[m4] = -tan_v2 + 2 * tan_v2 * (S2[m4] - 3.0)

    X_loc2 = R2
    Y_loc2 = R2 * yf2
    Z_loc2 = R2 * zf2

    X2 = X_loc2 * cos_t - Z_loc2 * sin_t
    Y2 = Y_loc2
    Z2 = (X_loc2 * sin_t + Z_loc2 * cos_t) + sensor_height

    s_rim2 = np.linspace(0, 4, 200)
    yf_rim2 = np.zeros_like(s_rim2)
    zf_rim2 = np.zeros_like(s_rim2)

    rm1 = s_rim2 <= 1.0
    rm2 = (s_rim2 > 1.0) & (s_rim2 <= 2.0)
    rm3 = (s_rim2 > 2.0) & (s_rim2 <= 3.0)
    rm4 = s_rim2 > 3.0

    yf_rim2[rm1] = -tan_h2 + 2 * tan_h2 * s_rim2[rm1]
    zf_rim2[rm1] = tan_v2
    yf_rim2[rm2] = tan_h2
    zf_rim2[rm2] = tan_v2 - 2 * tan_v2 * (s_rim2[rm2] - 1.0)
    yf_rim2[rm3] = tan_h2 - 2 * tan_h2 * (s_rim2[rm3] - 2.0)
    zf_rim2[rm3] = -tan_v2
    yf_rim2[rm4] = -tan_h2
    zf_rim2[rm4] = -tan_v2 + 2 * tan_v2 * (s_rim2[rm4] - 3.0)

    x_rim_loc2 = np.full_like(s_rim2, max_range)
    y_rim_loc2 = max_range * yf_rim2
    z_rim_loc2 = max_range * zf_rim2

    x_rim2 = x_rim_loc2 * cos_t - z_rim_loc2 * sin_t
    y_rim2 = y_rim_loc2
    z_rim2 = (x_rim_loc2 * sin_t + z_rim_loc2 * cos_t) + sensor_height

    s_vals2 = np.linspace(0, 4, 400)
    yf_vals2 = np.zeros_like(s_vals2)
    zf_vals2 = np.zeros_like(s_vals2)

    vm1 = s_vals2 <= 1.0
    vm2 = (s_vals2 > 1.0) & (s_vals2 <= 2.0)
    vm3 = (s_vals2 > 2.0) & (s_vals2 <= 3.0)
    vm4 = s_vals2 > 3.0

    yf_vals2[vm1] = -tan_h2 + 2 * tan_h2 * s_vals2[vm1]
    zf_vals2[vm1] = tan_v2
    yf_vals2[vm2] = tan_h2
    zf_vals2[vm2] = tan_v2 - 2 * tan_v2 * (s_vals2[vm2] - 1.0)
    yf_vals2[vm3] = tan_h2 - 2 * tan_h2 * (s_vals2[vm3] - 2.0)
    zf_vals2[vm3] = -tan_v2
    yf_vals2[vm4] = -tan_h2
    zf_vals2[vm4] = -tan_v2 + 2 * tan_v2 * (s_vals2[vm4] - 3.0)

    denom2 = cos_t - zf_vals2 * sin_t
    valid2 = denom2 > 1e-4
    r_vals2 = np.zeros_like(s_vals2)
    r_vals2[valid2] = d / denom2[valid2]

    mask2 = valid2 & (r_vals2 >= 0) & (r_vals2 <= max_range)
    if np.any(mask2):
        r_sub2 = r_vals2[mask2]
        yf_sub2 = yf_vals2[mask2]
        zf_sub2 = zf_vals2[mask2]

        x_loc2 = r_sub2
        y_loc2 = r_sub2 * yf_sub2
        z_loc2 = r_sub2 * zf_sub2

        x_int2 = x_loc2 * cos_t - z_loc2 * sin_t
        y_int2 = y_loc2
        z_int2 = (x_loc2 * sin_t + z_loc2 * cos_t) + sensor_height
    else:
        x_int2, y_int2, z_int2 = np.array([]), np.array([]), np.array([])

    return {
        "sensor_height": sensor_height,
        "ground_intersection_x": ground_intersection_x,
        "X1": X1, "Y1": Y1, "Z1": Z1,
        "x_rim1": x_rim1, "y_rim1": y_rim1, "z_rim1": z_rim1,
        "x_int1": x_int1, "y_int1": y_int1, "z_int1": z_int1,
        "X2": X2, "Y2": Y2, "Z2": Z2,
        "x_rim2": x_rim2, "y_rim2": y_rim2, "z_rim2": z_rim2,
        "x_int2": x_int2, "y_int2": y_int2, "z_int2": z_int2,
        "cos_t": cos_t,
    }


def get_intersection_summary(g):
    if len(g["y_int1"]) > 0:
        ym1, yM1 = g["y_int1"].min(), g["y_int1"].max()
        zm1, zM1 = g["z_int1"].min(), g["z_int1"].max()
        txt1 = f"US Cone: Y [{ym1:.2f}, {yM1:.2f}]m | Z [{zm1:.2f}, {zM1:.2f}]m"
    else:
        txt1 = "US Cone: No Intersection"

    if len(g["y_int2"]) > 0:
        ym2, yM2 = g["y_int2"].min(), g["y_int2"].max()
        zm2, zM2 = g["z_int2"].min(), g["z_int2"].max()
        txt2 = f"ToF Pyramid: Y [{ym2:.2f}, {yM2:.2f}]m | Z [{zm2:.2f}, {zM2:.2f}]m"
    else:
        txt2 = "ToF Pyramid: No Intersection"

    return f"{txt1} — {txt2}"


geom = compute_geometries(tilt_deg, d)
st.caption(f"Tilt: {tilt_deg:.1f}° | Object Plane X = {d:.2f}m | {get_intersection_summary(geom)}")

fig = go.Figure()

fig.add_trace(go.Surface(
    x=geom["X1"], y=geom["Y1"], z=geom["Z1"],
    name="US Cone", showscale=False, opacity=0.25,
    colorscale=[[0, "cornflowerblue"], [1, "cornflowerblue"]],
))
fig.add_trace(go.Scatter3d(
    x=geom["x_rim1"], y=geom["y_rim1"], z=geom["z_rim1"],
    mode="lines", name="US Rim", line=dict(color="navy", width=3, dash="dash"),
))
if len(geom["x_int1"]) > 0:
    fig.add_trace(go.Scatter3d(
        x=geom["x_int1"], y=geom["y_int1"], z=geom["z_int1"],
        mode="lines", name="US Intersection", line=dict(color="blue", width=5),
    ))

fig.add_trace(go.Surface(
    x=geom["X2"], y=geom["Y2"], z=geom["Z2"],
    name="ToF Pyramid", showscale=False, opacity=0.25,
    colorscale=[[0, "orchid"], [1, "orchid"]],
))
fig.add_trace(go.Scatter3d(
    x=geom["x_rim2"], y=geom["y_rim2"], z=geom["z_rim2"],
    mode="lines", name="ToF Rim", line=dict(color="purple", width=3, dash="dash"),
))
if len(geom["x_int2"]) > 0:
    fig.add_trace(go.Scatter3d(
        x=geom["x_int2"], y=geom["y_int2"], z=geom["z_int2"],
        mode="lines", name="ToF Intersection", line=dict(color="darkmagenta", width=5),
    ))

fig.add_trace(go.Scatter3d(
    x=[0, geom["ground_intersection_x"]], y=[0, 0], z=[geom["sensor_height"], 0],
    mode="lines", name="Perpendicular", line=dict(color="saddlebrown", width=4),
))
fig.add_trace(go.Scatter3d(
    x=[0], y=[0], z=[geom["sensor_height"]],
    mode="markers", name="Sensor", marker=dict(color="crimson", size=7),
))

gx = np.linspace(0, max(max_range * geom["cos_t"] + 1.0, geom["ground_intersection_x"] + 1.0), 10)
gy = np.linspace(-max_range * 0.8, max_range * 0.8, 10)
GX, GY = np.meshgrid(gx, gy)
GZ = np.zeros_like(GX)
fig.add_trace(go.Surface(
    x=GX, y=GY, z=GZ,
    name="Ground", showscale=False, opacity=0.15,
    colorscale=[[0, "green"], [1, "green"]],
))

py = np.linspace(-3.0, 3.0, 20)
pz = np.linspace(0, 3.5, 20)
PY, PZ = np.meshgrid(py, pz)
PX = np.full_like(PY, d)
fig.add_trace(go.Surface(
    x=PX, y=PY, z=PZ,
    name="Object Plane", showscale=False, opacity=0.2,
    colorscale=[[0, "orange"], [1, "orange"]],
))

fig.update_layout(
    height=680,
    scene=dict(
        xaxis=dict(title="X Depth (m)", range=[-0.5, max_range + 1.0]),
        yaxis=dict(title="Y Distance (m)", range=[-2.5, 2.5]),
        zaxis=dict(title="Z Height (m)", range=[0, 4.0]),
        aspectmode="manual",
        aspectratio=dict(x=max_range + 1.5, y=5.0, z=4.0),
    ),
)

with col_plot:
    st.plotly_chart(fig, use_container_width=True)
