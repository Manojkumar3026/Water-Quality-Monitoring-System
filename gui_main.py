
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import threading
import time
import final5m as main_script

# Global Variables
collected_data = []
predicted_data = []
model = None
ani = None  # To keep animation reference

# ============================
# 🎨 GUI Setup
# ============================
root = tk.Tk()
root.title("Water Quality Monitoring System (Simulated)")

# Adjust window size to 80% of screen resolution
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
window_width = int(screen_width * 0.8)
window_height = int(screen_height * 0.8)
root.geometry(f"{window_width}x{window_height}")

# Data Source Selection
tk.Label(root, text="Select Data Source:").pack()
data_source = ttk.Combobox(root, values=["Serial (SIM)", "ThingSpeak (SIM)"])
data_source.current(0)
data_source.pack()

# Serial Port/API Key Input
tk.Label(root, text="Enter Serial Port (e.g. COM4) or ThingSpeak API Key (use 'SIM' for simulation):").pack()
input_field = tk.Entry(root)
input_field.insert(0, "SIM")
input_field.pack()

# ThingSpeak Channel ID Input (hidden initially)
channel_label = tk.Label(root, text="Enter ThingSpeak Channel ID:")
channel_entry = tk.Entry(root)

def toggle_channel_input(event):
    if "ThingSpeak" in data_source.get():
        channel_label.pack()
        channel_entry.pack()
    else:
        channel_label.pack_forget()
        channel_entry.pack_forget()

data_source.bind("<<ComboboxSelected>>", toggle_channel_input)

# Start Button
start_button = tk.Button(root, text="Start Monitoring")
start_button.pack(pady=10)

# ============================
# 📊 Embedded Graphs
# ============================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
fig.tight_layout(pad=3.0)
ax1.set_title("Collected Data (pH, Turbidity, TDS)")
ax2.set_title("Predicted Data (pH, Turbidity, TDS)")

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# Recommendation Box
tk.Label(root, text="Recommendations:").pack()
recommendation_box = scrolledtext.ScrolledText(root, width=100, height=5)
recommendation_box.pack(fill=tk.X)

stop_flag = threading.Event()

# ============================
# 📡 Data Monitoring Thread
# ============================
def monitor_data():
    global model, collected_data, predicted_data

    choice = data_source.get()
    user_input = input_field.get().strip()

    if not user_input:
        messagebox.showerror("Error", "Missing required input!")
        return

    # Use simulation mode if user types SIM
    simulate = (user_input.upper() == "SIM")

    if "ThingSpeak" in choice and not simulate:
        api_key = user_input
        channel_id = channel_entry.get().strip()
        if not channel_id:
            messagebox.showerror("Error", "Channel ID required!")
            return
    else:
        api_key = None
        channel_id = None

    # Clear previous data
    collected_data = []
    predicted_data = []
    model = None
    stop_flag.clear()

    while not stop_flag.is_set():
        try:
            if "Serial" in choice:
                data = main_script.read_serial_sim(simulate=simulate)
            else:
                data = main_script.fetch_thingspeak(api_key if api_key else 'SIM', channel_id, simulate=simulate)

            if data:
                collected_data.append(data)
                print(f"Collected Data: {data}")

                # Train model after collecting 10 samples
                if len(collected_data) >= 10 and model is None:
                    X = np.array(collected_data)
                    y = np.array(collected_data)  # in this simple sim, predict next = current
                    model = main_script.train_model(X, y)
                    if model:
                        print("Model trained and saved.")

                if model:
                    predicted_data = main_script.predict_action(model, data)

                # Update recommendation box
                rec = main_script.get_recommendation(data[0], data[1], data[2])
                recommendation_box.delete(1.0, tk.END)
                recommendation_box.insert(tk.END, rec)

            # sleep to simulate real-time arrival
            time.sleep(1)

        except Exception as e:
            print("Monitoring error:", e)
            break

def start_monitoring():
    thread = threading.Thread(target=monitor_data, daemon=True)
    thread.start()
    start_button.config(state=tk.DISABLED)
    stop_button.config(state=tk.NORMAL)

def stop_monitoring():
    stop_flag.set()
    start_button.config(state=tk.NORMAL)
    stop_button.config(state=tk.DISABLED)

start_button.config(command=start_monitoring)

stop_button = tk.Button(root, text="Stop Monitoring", state=tk.DISABLED, command=stop_monitoring)
stop_button.pack(pady=5)

# Graph update function
def update_graph(i):
    try:
        ax1.clear()
        ax2.clear()
        ax1.set_title("Collected Data (pH, Turbidity, TDS)")
        ax2.set_title("Predicted Data (pH, Turbidity, TDS)")

        if collected_data:
            collected_arr = np.array(collected_data)
            ax1.plot(collected_arr[:, 0], label="pH")
            ax1.plot(collected_arr[:, 1], label="Turbidity")
            ax1.plot(collected_arr[:, 2], label="TDS")
            ax1.legend(loc='upper right')

        if predicted_data:
            pred_arr = np.array(predicted_data)
            # predicted_data might be 30x3; show first 30 or less
            ax2.plot(pred_arr[:, 0], label="pH (Predicted)")
            ax2.plot(pred_arr[:, 1], label="Turbidity (Predicted)")
            ax2.plot(pred_arr[:, 2], label="TDS (Predicted)")
            ax2.legend(loc='upper right')

        canvas.draw_idle()
    except Exception as e:
        print("Update graph error:", e)

ani = animation.FuncAnimation(fig, update_graph, interval=1500)

# Start Tkinter main loop
if __name__ == '__main__':
    root.mainloop()
