#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
噪声振动数据采集保存程序（增强版）
硬件配置:
- NI 9234: 4通道动态信号采集模块
- GRAS 46AE: 测量麦克风（噪声传感器）
- 三个单向加速度计：可替换为不同型号的振动传感器

功能:
- 固定51.2kHz采样率
- 4通道同步采集（1路噪声 + 3轴振动）
- 麦克风自动标定（使用1000Hz 94dB标准声源）
- 定时采集，时间到自动停止
- OK/NG人工分类保存
- 实时波形显示和指标计算
"""

import nidaqmx
from nidaqmx.constants import (
    AcquisitionType,
    Edge,
    VoltageUnits,
    IEPEUnits,
    AICoupling,
    AISensitivityUnits,
    TerminalConfiguration,
)
import numpy as np
from datetime import datetime
import os
import time
import threading
import queue
import json
import csv
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import warnings
warnings.filterwarnings("ignore")


class NoiseVibrationAcquisition:
    """噪声振动数据采集类（支持自动标定和OK/NG分类）"""
    
    def __init__(
        self,
        device_name: str = "Dev1",
        sample_rate: float = 51200.0,  # 固定51.2kHz
        iepe_excitation: float = 4.0e-3,  # 4mA IEPE激励电流
    ):
        """
        初始化采集系统
        
        参数:
            device_name: NI设备名称，如"Dev1"
            sample_rate: 采样率(Hz)，固定51.2kHz
            iepe_excitation: IEPE激励电流(A)
        """
        self.device_name = device_name
        self.sample_rate = sample_rate  # 固定51200Hz
        self.iepe_excitation = iepe_excitation
        
        # 传感器灵敏度配置
        # CH0: GRAS 46AE麦克风灵敏度 (mV/Pa)
        self.mic_sensitivity = 50.0  # 典型值，可通过标定更新
        self.mic_calibrated = False
        
        # CH1-3: 三个单向加速度计灵敏度 (mV/(m/s²))
        # 后期可更换不同型号，分别设置
        self.accel_sensitivities = [100.0, 100.0, 100.0]  # [X轴，Y轴，Z轴]
        self.accel_units = ["m/s²", "m/s²", "m/s²"]  # 单位
        
        # 标定参数
        self.calibration_pressure_db = 94.0  # 标准声源声压级(dB)
        self.calibration_frequency = 1000  # Hz
        self.calibration_duration = 3.0  # 标定采集时间(秒)
        
        # 数据存储
        self.data_queue = queue.Queue()
        self.is_acquiring = False
        self.acquisition_thread = None
        self.stop_event = threading.Event()
        self.current_data = None
        self.current_time = None
        
        # 创建数据保存目录
        self.base_data_dir = "acquisition_data"
        self.ok_dir = os.path.join(self.base_data_dir, "OK")
        self.ng_dir = os.path.join(self.base_data_dir, "NG")
        os.makedirs(self.ok_dir, exist_ok=True)
        os.makedirs(self.ng_dir, exist_ok=True)
        
        print("=" * 60)
        print("噪声振动数据采集系统（增强版）")
        print("=" * 60)
        print(f"设备：{self.device_name}")
        print(f"采样率：{self.sample_rate} Hz (固定)")
        print(f"IEPE激励电流：{self.iepe_excitation * 1000:.1f} mA")
        print(f"麦克风灵敏度：{self.mic_sensitivity} mV/Pa (未标定)" if not self.mic_calibrated else f"麦克风灵敏度：{self.mic_sensitivity} mV/Pa (已标定)")
        print(f"加速度计灵敏度：X={self.accel_sensitivities[0]}, Y={self.accel_sensitivities[1]}, Z={self.accel_sensitivities[2]} mV/(m/s²)")
        print("=" * 60)
    
    def configure_microphone_channel(self, task, physical_channel: str, sensitivity: float = None):
        """配置麦克风通道（声压IEPE）"""
        if sensitivity is None:
            sensitivity = self.mic_sensitivity
            
        task.ai_channels.add_ai_sound_pressure_iepe(
            physical_channel=physical_channel,
            name_to_assign_to_channel="Microphone",
            terminal_config=TerminalConfiguration.GROUND,
            min_val=-100.0,
            max_val=100.0,
            units=IEPEUnits.PASCALS,
            sensitivity=sensitivity,
            sensitivity_units=AISensitivityUnits.MVOLTS_PER_PASCAL,
            iepe_excitation_current_source=self.iepe_excitation,
        )
        print(f"✓ 麦克风通道已配置：{physical_channel}, 灵敏度={sensitivity} mV/Pa")
    
    def configure_accelerometer_channel(self, task, physical_channel: str, axis_name: str, 
                                        sensitivity: float = None, index: int = 0):
        """配置加速度计通道（加速度IEPE）"""
        if sensitivity is None:
            sensitivity = self.accel_sensitivities[index]
            
        task.ai_channels.add_ai_accel_chan_iepe(
            physical_channel=physical_channel,
            name_to_assign_to_channel=axis_name,
            terminal_config=TerminalConfiguration.GROUND,
            min_val=-500.0,
            max_val=500.0,
            units=IEPEUnits.METERS_PER_SECOND_SQUARED,
            sensitivity=sensitivity,
            sensitivity_units=AISensitivityUnits.MVOLTS_PER_METERS_PER_SECOND_SQUARED,
            iepe_excitation_current_source=self.iepe_excitation,
        )
        print(f"✓ {axis_name}轴加速度计通道已配置：{physical_channel}, 灵敏度={sensitivity} mV/(m/s²)")
    
    def calibrate_microphone(self, callback=None):
        """
        麦克风自动标定流程
        使用1000Hz 94dB标准声源进行灵敏度自动标定
        
        原理:
        - 94dB SPL = 1 Pa (参考声压20μPa)
        - 采集标准声源信号，计算RMS电压
        - 灵敏度 = 电压 / 声压 = 电压 / 1Pa = 电压值(mV/Pa)
        """
        if callback:
            callback("开始麦克风标定...")
        
        print("\n" + "=" * 60)
        print("麦克风自动标定流程")
        print("=" * 60)
        print(f"标准声源：{self.calibration_frequency}Hz, {self.calibration_pressure_db}dB")
        print(f"参考声压：1 Pa (94dB SPL)")
        print("请确保麦克风已安装到标准声源上...")
        
        try:
            # 临时使用默认灵敏度采集
            temp_sensitivity = 50.0  # 临时值
            
            with nidaqmx.Task() as task:
                # 配置麦克风通道
                self.configure_microphone_channel(
                    task, 
                    f"{self.device_name}/ai0", 
                    sensitivity=temp_sensitivity
                )
                
                # 配置采样
                task.timing.cfg_samp_clk_timing(
                    rate=self.sample_rate,
                    active_edge=Edge.RISING,
                    acquisition_type=AcquisitionType.FINITE,
                    samps_per_chan=int(self.sample_rate * self.calibration_duration),
                )
                
                if callback:
                    callback(f"采集中... ({self.calibration_duration}秒)")
                
                # 读取数据
                data = task.read(number_of_samples_per_channel=int(self.sample_rate * self.calibration_duration))
                data = np.array(data)
                
                # 计算RMS电压 (V)
                voltage_rms = np.sqrt(np.mean(data ** 2))
                voltage_rms_mv = voltage_rms * 1000  # 转换为mV
                
                # 94dB = 1 Pa，所以灵敏度 = 电压(mV) / 1Pa
                calibrated_sensitivity = voltage_rms_mv / 1.0
                
                print(f"\n标定结果:")
                print(f"  采集电压RMS: {voltage_rms_mv:.3f} mV")
                print(f"  标准声压：1.0 Pa (94dB)")
                print(f"  计算灵敏度：{calibrated_sensitivity:.3f} mV/Pa")
                
                # 验证合理性 (GRAS 46AE典型值约40-60 mV/Pa)
                if 10.0 <= calibrated_sensitivity <= 200.0:
                    self.mic_sensitivity = calibrated_sensitivity
                    self.mic_calibrated = True
                    result_msg = f"✓ 标定成功！新灵敏度：{calibrated_sensitivity:.3f} mV/Pa"
                    print(result_msg)
                    if callback:
                        callback(result_msg)
                    return True
                else:
                    warning_msg = f"⚠ 标定值异常({calibrated_sensitivity:.3f} mV/Pa)，请检查连接"
                    print(warning_msg)
                    if callback:
                        callback(warning_msg)
                    return False
                    
        except Exception as e:
            error_msg = f"✗ 标定失败：{str(e)}"
            print(error_msg)
            if callback:
                callback(error_msg)
            return False
    
    def acquire_data(self, duration: float, callback=None):
        """
        采集数据
        
        参数:
            duration: 采集时间(秒)
            callback: 回调函数，用于更新UI
        """
        self.stop_event.clear()
        self.is_acquiring = True
        
        def acquisition_worker():
            try:
                if callback:
                    callback(f"开始采集：{duration}秒 @ {self.sample_rate}Hz")
                
                print(f"\n开始采集：{duration}秒，采样率{self.sample_rate}Hz")
                
                with nidaqmx.Task() as task:
                    # 配置4个通道
                    # CH0: 麦克风
                    self.configure_microphone_channel(
                        task, 
                        f"{self.device_name}/ai0", 
                        self.mic_sensitivity
                    )
                    
                    # CH1-3: 三轴加速度计
                    for i in range(3):
                        self.configure_accelerometer_channel(
                            task,
                            f"{self.device_name}/ai{i+1}",
                            f"Accel_{['X', 'Y', 'Z'][i]}",
                            self.accel_sensitivities[i],
                            i
                        )
                    
                    # 配置采样
                    total_samples = int(self.sample_rate * duration)
                    task.timing.cfg_samp_clk_timing(
                        rate=self.sample_rate,
                        active_edge=Edge.RISING,
                        acquisition_type=AcquisitionType.FINITE,
                        samps_per_chan=total_samples,
                    )
                    
                    if callback:
                        callback("采集中...")
                    
                    start_time = time.time()
                    
                    # 读取所有数据
                    data = task.read(number_of_samples_per_channel=total_samples, timeout=duration + 10)
                    data = np.array(data)  # shape: (4, samples)
                    
                    elapsed = time.time() - start_time
                    print(f"采集完成：{elapsed:.2f}秒，获取 {data.shape[1]} 个样本")
                    
                    # 生成时间向量
                    time_vector = np.arange(data.shape[1]) / self.sample_rate
                    
                    # 存储数据
                    self.current_time = time_vector
                    self.current_data = data
                    
                    if callback:
                        callback(f"采集完成！时长：{elapsed:.2f}秒")
                    
                    self.is_acquiring = False
                    
            except Exception as e:
                error_msg = f"采集错误：{str(e)}"
                print(error_msg)
                if callback:
                    callback(error_msg)
                self.is_acquiring = False
        
        # 启动采集线程
        self.acquisition_thread = threading.Thread(target=acquisition_worker, daemon=True)
        self.acquisition_thread.start()
    
    def save_data(self, data: np.ndarray, time_vector: np.ndarray, 
                  classification: str, notes: str = "", base_dir: str = None):
        """
        保存数据到文件
        
        参数:
            data: 采集数据 (4, samples)
            time_vector: 时间向量
            classification: 分类 ("OK" 或 "NG")
            notes: 备注信息
            base_dir: 保存目录
        """
        if base_dir is None:
            base_dir = self.ok_dir if classification == "OK" else self.ng_dir
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{classification}"
        if notes.strip():
            filename += f"_{notes.strip().replace(' ', '_')}"
        
        # 保存CSV
        csv_path = os.path.join(base_dir, f"{filename}.csv")
        header = ["Time(s)", "Noise(Pa)", "Accel_X(m/s²)", "Accel_Y(m/s²)", "Accel_Z(m/s²)"]
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i in range(len(time_vector)):
                row = [
                    time_vector[i],
                    data[0, i],  # Noise
                    data[1, i],  # Accel X
                    data[2, i],  # Accel Y
                    data[3, i],  # Accel Z
                ]
                writer.writerow(row)
        
        # 保存元数据JSON
        meta_path = os.path.join(base_dir, f"{filename}.json")
        metadata = {
            "timestamp": timestamp,
            "classification": classification,
            "notes": notes,
            "sample_rate": self.sample_rate,
            "duration_seconds": len(time_vector) / self.sample_rate,
            "samples": len(time_vector),
            "sensors": {
                "microphone": {
                    "model": "GRAS 46AE",
                    "sensitivity_mV_Pa": self.mic_sensitivity,
                    "calibrated": self.mic_calibrated,
                },
                "accelerometers": [
                    {"axis": "X", "sensitivity_mV_ms2": self.accel_sensitivities[0]},
                    {"axis": "Y", "sensitivity_mV_ms2": self.accel_sensitivities[1]},
                    {"axis": "Z", "sensitivity_mV_ms2": self.accel_sensitivities[2]},
                ]
            },
            "statistics": {
                "noise_rms_Pa": float(np.sqrt(np.mean(data[0, :]**2))),
                "noise_peak_Pa": float(np.max(np.abs(data[0, :]))),
                "accel_x_rms": float(np.sqrt(np.mean(data[1, :]**2))),
                "accel_y_rms": float(np.sqrt(np.mean(data[2, :]**2))),
                "accel_z_rms": float(np.sqrt(np.mean(data[3, :]**2))),
            }
        }
        
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 数据已保存：{csv_path}")
        print(f"✓ 元数据已保存：{meta_path}")
        
        return csv_path, meta_path
    
    def calculate_metrics(self, data: np.ndarray):
        """计算实时指标"""
        if data is None or data.shape[1] == 0:
            return {}
        
        # 噪声指标
        noise_rms = np.sqrt(np.mean(data[0, :]**2))
        noise_peak = np.max(np.abs(data[0, :]))
        # 声压级 dB (参考20μPa)
        noise_spl = 20 * np.log10(noise_rms / 20e-6) if noise_rms > 0 else 0
        
        # 振动指标 (各轴独立)
        accel_rms = [np.sqrt(np.mean(data[i+1, :]**2)) for i in range(3)]
        accel_peak = [np.max(np.abs(data[i+1, :])) for i in range(3)]
        
        return {
            "noise_rms_Pa": noise_rms,
            "noise_peak_Pa": noise_peak,
            "noise_spl_dB": noise_spl,
            "accel_x_rms": accel_rms[0],
            "accel_y_rms": accel_rms[1],
            "accel_z_rms": accel_rms[2],
            "accel_x_peak": accel_peak[0],
            "accel_y_peak": accel_peak[1],
            "accel_z_peak": accel_peak[2],
        }


class AcquisitionGUI:
    """图形用户界面"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("噪声振动数据采集系统 (51.2kHz固定 + 自动标定)")
        self.root.geometry("1400x900")
        
        # 初始化采集系统
        self.acquisition = NoiseVibrationAcquisition()
        
        # 变量
        self.duration_var = tk.StringVar(value="10.0")
        self.notes_var = tk.StringVar()
        self.status_var = tk.StringVar(value="就绪")
        self.calibration_result_var = tk.StringVar(value="未标定")
        
        # 创建界面
        self.create_ui()
        
        # 检测设备
        self.check_device()
    
    def create_ui(self):
        """创建用户界面"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # ===== 顶部控制区 =====
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", padding="10")
        control_frame.grid(row=0, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 采样时间设置
        ttk.Label(control_frame, text="采样时间(秒):").grid(row=0, column=0, padx=5)
        self.duration_entry = ttk.Entry(control_frame, textvariable=self.duration_var, width=10)
        self.duration_entry.grid(row=0, column=1, padx=5)
        
        # 采样率显示（固定）
        ttk.Label(control_frame, text="采样率: 51200 Hz (固定)").grid(row=0, column=2, padx=20)
        
        # 标定按钮
        self.calibrate_btn = ttk.Button(
            control_frame, 
            text="🎤 麦克风标定 (94dB)",
            command=self.run_calibration
        )
        self.calibrate_btn.grid(row=0, column=3, padx=10)
        
        self.calib_label = ttk.Label(
            control_frame, 
            textvariable=self.calibration_result_var,
            foreground="gray"
        )
        self.calib_label.grid(row=0, column=4, padx=10)
        
        # 开始/停止按钮
        self.start_btn = ttk.Button(
            control_frame, 
            text="▶ 开始采集",
            command=self.start_acquisition,
            style="Accent.TButton"
        )
        self.start_btn.grid(row=0, column=5, padx=20)
        
        # 状态显示
        self.status_label = ttk.Label(
            control_frame, 
            textvariable=self.status_var,
            font=("Arial", 10, "bold")
        )
        self.status_label.grid(row=0, column=6, padx=20)
        
        # ===== 波形显示区 =====
        plot_frame = ttk.LabelFrame(main_frame, text="实时波形", padding="10")
        plot_frame.grid(row=1, column=0, columnspan=4, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # 创建matplotlib图形
        self.fig, self.axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
        self.fig.tight_layout(pad=3.0)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.lines = []
        colors = ['blue', 'red', 'green', 'purple']
        titles = ['噪声 (Pa)', 'X轴振动 (m/s²)', 'Y轴振动 (m/s²)', 'Z轴振动 (m/s²)']
        
        for i, (ax, color, title) in enumerate(zip(self.axes, colors, titles)):
            ax.set_title(title)
            ax.set_ylabel('Amplitude')
            ax.grid(True, alpha=0.3)
            line, = ax.plot([], [], color=color, linewidth=0.5)
            self.lines.append(line)
        
        self.axes[-1].set_xlabel('Time (s)')
        
        # ===== 指标显示区 =====
        metrics_frame = ttk.LabelFrame(main_frame, text="实时指标", padding="10")
        metrics_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.metrics_labels = {}
        metrics = [
            ("noise_spl", "噪声声压级", "dB"),
            ("noise_rms", "噪声RMS", "Pa"),
            ("accel_x_rms", "X轴振动RMS", "m/s²"),
            ("accel_y_rms", "Y轴振动RMS", "m/s²"),
            ("accel_z_rms", "Z轴振动RMS", "m/s²"),
        ]
        
        for i, (key, label, unit) in enumerate(metrics):
            row = i // 3
            col = (i % 3) * 2
            ttk.Label(metrics_frame, text=f"{label}:").grid(row=row, column=col, padx=10, pady=5, sticky=tk.E)
            lbl = ttk.Label(metrics_frame, text="--", font=("Consolas", 12))
            lbl.grid(row=row, column=col+1, padx=5, pady=5, sticky=tk.W)
            self.metrics_labels[key] = lbl
        
        # ===== 分类保存区 =====
        save_frame = ttk.LabelFrame(main_frame, text="数据分类保存", padding="10")
        save_frame.grid(row=2, column=2, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(save_frame, text="备注:").grid(row=0, column=0, padx=5)
        self.notes_entry = ttk.Entry(save_frame, textvariable=self.notes_var, width=30)
        self.notes_entry.grid(row=0, column=1, padx=5)
        
        self.ok_btn = ttk.Button(
            save_frame,
            text="✓ OK (合格)",
            command=lambda: self.save_classification("OK"),
            style="Success.TButton"
        )
        self.ok_btn.grid(row=0, column=2, padx=20)
        
        self.ng_btn = ttk.Button(
            save_frame,
            text="✗ NG (不合格)",
            command=lambda: self.save_classification("NG"),
            style="Danger.TButton"
        )
        self.ng_btn.grid(row=0, column=3, padx=10)
        
        # 禁用OK/NG按钮（采集完成后启用）
        self.ok_btn.state(['disabled'])
        self.ng_btn.state(['disabled'])
        
        # ===== 配置说明 =====
        info_frame = ttk.LabelFrame(main_frame, text="传感器配置", padding="10")
        info_frame.grid(row=3, column=0, columnspan=4, sticky=(tk.W, tk.E))
        
        config_text = (
            f"CH0: GRAS 46AE 麦克风 | 灵敏度: {self.acquisition.mic_sensitivity} mV/Pa "
            f"{'(已标定)' if self.acquisition.mic_calibrated else '(未标定)'}\n"
            f"CH1: X轴加速度计 | 灵敏度: {self.acquisition.accel_sensitivities[0]} mV/(m/s²)\n"
            f"CH2: Y轴加速度计 | 灵敏度: {self.acquisition.accel_sensitivities[1]} mV/(m/s²)\n"
            f"CH3: Z轴加速度计 | 灵敏度: {self.acquisition.accel_sensitivities[2]} mV/(m/s²)\n"
            f"数据保存路径：OK→{self.acquisition.ok_dir} | NG→{self.acquisition.ng_dir}"
        )
        ttk.Label(info_frame, text=config_text, justify=tk.LEFT).grid(row=0, column=0, sticky=tk.W)
        
        # 配置样式
        style = ttk.Style()
        style.configure("Accent.TButton", foreground="green")
        style.configure("Success.TButton", foreground="green")
        style.configure("Danger.TButton", foreground="red")
    
    def check_device(self):
        """检测NI设备"""
        try:
            system = nidaqmx.system.System.local()
            devices = [device.name for device in system.devices]
            
            if self.acquisition.device_name in devices:
                self.status_var.set(f"设备就绪：{self.acquisition.device_name}")
                print(f"✓ 检测到设备：{self.acquisition.device_name}")
            else:
                available = ", ".join(devices) if devices else "无"
                msg = f"未找到设备 {self.acquisition.device_name}，可用设备：{available}"
                self.status_var.set(msg)
                print(f"⚠ {msg}")
                messagebox.showwarning("设备警告", msg)
        except Exception as e:
            msg = f"设备检测失败：{str(e)}"
            self.status_var.set(msg)
            print(f"✗ {msg}")
    
    def update_status(self, message: str):
        """更新状态栏（线程安全）"""
        self.root.after(0, lambda: self.status_var.set(message))
    
    def update_calibration_result(self, message: str):
        """更新标定结果显示"""
        self.root.after(0, lambda: self.calibration_result_var.set(message))
        if "成功" in message or "✓" in message:
            self.root.after(0, lambda: self.calib_label.config(foreground="green"))
        elif "失败" in message or "✗" in message or "⚠" in message:
            self.root.after(0, lambda: self.calib_label.config(foreground="red"))
    
    def run_calibration(self):
        """运行麦克风标定流程"""
        def calibration_callback(msg):
            self.update_calibration_result(msg)
            self.update_status(msg)
        
        # 确认对话框
        confirm = messagebox.askyesno(
            "麦克风标定",
            "请确保:\n1. GRAS 46AE麦克风已安装到1000Hz 94dB标准声源上\n2. 环境安静无干扰\n\n是否开始标定？"
        )
        
        if not confirm:
            return
        
        self.calibrate_btn.state(['disabled'])
        self.start_btn.state(['disabled'])
        
        # 在后台线程执行标定
        def do_calibration():
            success = self.acquisition.calibrate_microphone(calibration_callback)
            
            self.root.after(0, lambda: self.calibrate_btn.state(['!disabled']))
            self.root.after(0, lambda: self.start_btn.state(['!disabled']))
            
            if success:
                self.root.after(0, lambda: messagebox.showinfo("标定成功", 
                    f"麦克风灵敏度已更新为:\n{self.acquisition.mic_sensitivity:.3f} mV/Pa"))
                # 更新界面显示
                self.update_config_info()
        
        thread = threading.Thread(target=do_calibration, daemon=True)
        thread.start()
    
    def update_config_info(self):
        """更新配置信息显示"""
        # 重新获取info_frame并更新
        for widget in self.root.winfo_children():
            for child in widget.winfo_children():
                if isinstance(child, ttk.LabelFrame) and child.cget("text") == "传感器配置":
                    for label in child.winfo_children():
                        if isinstance(label, ttk.Label):
                            config_text = (
                                f"CH0: GRAS 46AE 麦克风 | 灵敏度：{self.acquisition.mic_sensitivity:.3f} mV/Pa "
                                f"{'(已标定)' if self.acquisition.mic_calibrated else '(未标定)'}\n"
                                f"CH1: X轴加速度计 | 灵敏度：{self.acquisition.accel_sensitivities[0]} mV/(m/s²)\n"
                                f"CH2: Y轴加速度计 | 灵敏度：{self.acquisition.accel_sensitivities[1]} mV/(m/s²)\n"
                                f"CH3: Z轴加速度计 | 灵敏度：{self.acquisition.accel_sensitivities[2]} mV/(m/s²)\n"
                                f"数据保存路径：OK→{self.acquisition.ok_dir} | NG→{self.acquisition.ng_dir}"
                            )
                            label.config(text=config_text)
    
    def start_acquisition(self):
        """开始采集"""
        try:
            duration = float(self.duration_var.get())
            if duration <= 0:
                raise ValueError("采样时间必须大于0")
        except ValueError as e:
            messagebox.showerror("参数错误", f"请输入有效的采样时间：{e}")
            return
        
        # 重置界面
        self.notes_var.set("")
        self.ok_btn.state(['disabled'])
        self.ng_btn.state(['disabled'])
        self.start_btn.state(['disabled'])
        
        def acquisition_callback(msg):
            self.update_status(msg)
            if "采集完成" in msg:
                self.root.after(0, lambda: self.start_btn.state(['!disabled']))
                self.root.after(0, lambda: self.ok_btn.state(['!disabled']))
                self.root.after(0, lambda: self.ng_btn.state(['!disabled']))
                self.root.after(0, lambda: self.update_plot())
                self.root.after(0, lambda: self.update_metrics())
        
        # 开始采集
        self.acquisition.acquire_data(duration, callback=acquisition_callback)
    
    def update_plot(self):
        """更新波形图"""
        data = self.acquisition.current_data
        time_vec = self.acquisition.current_time
        
        if data is None or time_vec is None:
            return
        
        # 限制显示点数（避免太密）
        max_points = 5000
        step = max(1, len(time_vec) // max_points)
        
        for i, ax in enumerate(self.axes):
            self.lines[i].set_data(time_vec[::step], data[i, ::step])
            ax.relim()
            ax.autoscale_view()
        
        self.canvas.draw_idle()
    
    def update_metrics(self):
        """更新指标显示"""
        data = self.acquisition.current_data
        if data is None:
            return
        
        metrics = self.acquisition.calculate_metrics(data)
        
        if "noise_spl_dB" in metrics:
            self.metrics_labels["noise_spl"].config(text=f"{metrics['noise_spl_dB']:.1f}")
        if "noise_rms_Pa" in metrics:
            self.metrics_labels["noise_rms"].config(text=f"{metrics['noise_rms_Pa']:.4f}")
        if "accel_x_rms" in metrics:
            self.metrics_labels["accel_x_rms"].config(text=f"{metrics['accel_x_rms']:.4f}")
        if "accel_y_rms" in metrics:
            self.metrics_labels["accel_y_rms"].config(text=f"{metrics['accel_y_rms']:.4f}")
        if "accel_z_rms" in metrics:
            self.metrics_labels["accel_z_rms"].config(text=f"{metrics['accel_z_rms']:.4f}")
    
    def save_classification(self, classification: str):
        """分类保存数据"""
        if self.acquisition.current_data is None:
            messagebox.showwarning("警告", "没有可保存的数据")
            return
        
        notes = self.notes_var.get()
        
        # 保存数据
        csv_path, meta_path = self.acquisition.save_data(
            self.acquisition.current_data,
            self.acquisition.current_time,
            classification,
            notes
        )
        
        msg = f"数据已保存为{classification}:\n{os.path.basename(csv_path)}"
        if notes:
            msg += f"\n备注：{notes}"
        
        messagebox.showinfo("保存成功", msg)
        print(f"✓ 数据分类保存：{classification}, 文件：{csv_path}")
        
        # 重置按钮状态
        self.ok_btn.state(['disabled'])
        self.ng_btn.state(['disabled'])
        self.notes_var.set("")


def main():
    """主函数"""
    root = tk.Tk()
    app = AcquisitionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
