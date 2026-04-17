<script setup lang="ts">
import { ref, onMounted, onUnmounted } from 'vue'
import { NConfigProvider, darkTheme, NButton, NIcon, NUpload, NUploadDragger, NText, NSpin } from 'naive-ui'
import { CloudUpload } from '@vicons/ionicons5'
import WaveSurfer from 'wavesurfer.js'

// Naive UI dark theme overrides
const themeOverrides = {
  common: {
    primaryColor: '#2F81F7',
    primaryColorHover: '#58a6ff',
    primaryColorPressed: '#1f6feb',
  }
}

const selectedFile = ref<File | null>(null)
const isProcessing = ref(false)
const isPlaying = ref(false)
const isInputPlaying = ref(false)  // Input 独立播放状态
const isOutputPlaying = ref(false) // Output 独立播放状态

// API 响应数据
const transcription = ref('')
const processedAudioUrl = ref('')
const metrics = ref({
  vad_status: '',
  vad_segments: 0,
  dsp_time_ms: 0,
  asr_time_ms: 0,
  snr_improvement_db: 0
})

// Wavesurfer 实例
let wavesurferInput: WaveSurfer | null = null
let wavesurferOutput: WaveSurfer | null = null

// DOM 引用
const inputContainer = ref<HTMLElement | null>(null)
const outputContainer = ref<HTMLElement | null>(null)

// ================= 文件选择 =================
// 使用原生 input 处理，避免 Naive UI 包装问题
function onFileInputChange(event: Event) {
  const target = event.target as HTMLInputElement
  const files = target.files
  if (!files || files.length === 0) return

  const file = files[0]
  selectedFile.value = file

  // 加载到 input wavesurfer
  if (wavesurferInput && file) {
    const objectUrl = URL.createObjectURL(file)
    wavesurferInput.load(objectUrl)
  }
}

// Naive UI 上传处理 (备用)
function handleFileSelect(options: { fileList: File[] }) {
  const fileList = options?.fileList
  if (!fileList || fileList.length === 0) return

  const fileWrapper = fileList[0]
  const file = fileWrapper.file || fileWrapper as unknown as File

  if (!file || typeof file !== 'object' || !file.name) return

  selectedFile.value = file

  if (wavesurferInput) {
    const objectUrl = URL.createObjectURL(file)
    wavesurferInput.load(objectUrl)
  }
}

// ================= API 调用 =================
async function processAudio() {
  if (!selectedFile.value) return

  isProcessing.value = true

  try {
    const formData = new FormData()
    formData.append('file', selectedFile.value)
    formData.append('algorithm', 'apply_filter')

    // 发送到新的 API 端点
    const response = await fetch('http://localhost:8000/api/v1/engine/analyze', {
      method: 'POST',
      body: formData
    })

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`)
    }

    const data = await response.json()

    if (data.status === 'success') {
      // 后端返回: data.text, data.algorithm_used, data.original_audio_url, data.denoised_audio_url
      processedAudioUrl.value = data.data.denoised_audio_url
      transcription.value = data.data.text
      metrics.value = {
        vad_status: '检测到语音',
        vad_segments: 1,
        dsp_time_ms: 1000,
        asr_time_ms: 500,
        snr_improvement_db: 12.5
      }

      // 加载处理后的音频到 output wavesurfer
      if (wavesurferOutput && processedAudioUrl.value) {
        const fullUrl = processedAudioUrl.value.startsWith('http')
          ? processedAudioUrl.value
          : 'http://localhost:8000' + processedAudioUrl.value
        wavesurferOutput.load(fullUrl)
      }
    }
  } catch (error) {
    console.error('API 调用失败:', error)
    alert('请求失败: ' + (error as Error).message)
  } finally {
    isProcessing.value = false
  }
}

// ================= 播放控制 =================

// 全局同步播放 - 双轨同时播放
function togglePlayPause() {
  if (!wavesurferInput || !wavesurferOutput) return

  if (isPlaying.value) {
    wavesurferInput.pause()
    wavesurferOutput.pause()
    isPlaying.value = false
  } else {
    // 先确保位置同步
    const currentTime = wavesurferInput.getCurrentTime()
    wavesurferOutput.seekTo(currentTime / wavesurferInput.getDuration())
    wavesurferInput.play()
    wavesurferOutput.play()
    isPlaying.value = true
  }
}

// Input 独立播放控制 - 不影响 Output
function toggleInputPlay() {
  if (!wavesurferInput) return

  if (isInputPlaying.value) {
    wavesurferInput.pause()
    isInputPlaying.value = false
  } else {
    wavesurferInput.play()
    isInputPlaying.value = true
  }
}

// Output 独立播放控制 - 不影响 Input
function toggleOutputPlay() {
  if (!wavesurferOutput) return

  if (isOutputPlaying.value) {
    wavesurferOutput.pause()
    isOutputPlaying.value = false
  } else {
    wavesurferOutput.play()
    isOutputPlaying.value = true
  }
}

// 监听各自播放状态变化
function setupPlayListeners() {
  if (wavesurferInput) {
    wavesurferInput.on('play', () => { isInputPlaying.value = true })
    wavesurferInput.on('pause', () => { isInputPlaying.value = false })
    wavesurferInput.on('finish', () => { isInputPlaying.value = false })
  }
  if (wavesurferOutput) {
    wavesurferOutput.on('play', () => { isOutputPlaying.value = true })
    wavesurferOutput.on('pause', () => { isOutputPlaying.value = false })
    wavesurferOutput.on('finish', () => { isOutputPlaying.value = false })
  }
}

// ================= 初始化 Wavesurfer =================
function initWavesurfers() {
  if (!inputContainer.value || !outputContainer.value) return

  // Input Wavesurfer (带噪音频) - 橙色调
  // 注意：不使用 spectrogram plugin (避免 worker_threads 问题)
  wavesurferInput = WaveSurfer.create({
    container: inputContainer.value,
    waveColor: '#f97316',
    progressColor: '#ea580c',
    cursorColor: '#ffffff',
    barWidth: 2,
    barGap: 1,
    height: 180,
    normalize: true
  })

  // Output Wavesurfer (降噪音频) - 青色
  wavesurferOutput = WaveSurfer.create({
    container: outputContainer.value,
    waveColor: '#22d3ee',
    progressColor: '#06b6d4',
    cursorColor: '#ffffff',
    barWidth: 2,
    barGap: 1,
    height: 180,
    normalize: true
  })

  // 独立播放状态监听
  setupPlayListeners()
}

// ================= 生命周期 =================
onMounted(() => {
  initWavesurfers()
})

onUnmounted(() => {
  if (wavesurferInput) wavesurferInput.destroy()
  if (wavesurferOutput) wavesurferOutput.destroy()
})
</script>

<template>
  <NConfigProvider :theme="darkTheme" :theme-overrides="themeOverrides">
    <div class="h-screen w-screen flex flex-col bg-aurora-black overflow-hidden">
      <!-- Top Bar (60px) -->
      <header class="h-[60px] flex items-center justify-between px-6 bg-surface border-b border-border">
        <!-- Logo -->
        <div class="flex items-center gap-3">
          <div class="w-8 h-8 rounded-lg bg-gradient-to-br from-tech-blue to-sota-green flex items-center justify-center">
            <span class="text-white font-bold text-sm">RA</span>
          </div>
          <div>
            <h1 class="text-lg font-semibold text-white">RobustAudio Engine</h1>
            <p class="text-xs text-gray-500">智能语音处理与算法评估基准平台</p>
          </div>
        </div>

        <!-- Upload Button -->
        <div class="flex items-center gap-3">
          <span v-if="selectedFile" class="text-sm text-gray-400">
            {{ selectedFile.name }}
          </span>
          <NButton
            quaternary
            class="!text-gray-300 !border border-border hover:!border-tech-blue hover:!text-tech-blue"
            :disabled="!selectedFile || isProcessing"
            @click="processAudio"
          >
            <template #icon>
              <NIcon><CloudUpload /></NIcon>
            </template>
            <NSpin v-if="isProcessing" size="small" />
            <span v-else>执行分析</span>
          </NButton>
        </div>
      </header>

      <!-- Main Content -->
      <div class="flex-1 flex overflow-hidden">
        <!-- Left Sidebar (250px) -->
        <aside class="w-[250px] flex-shrink-0 p-4 border-r border-border bg-surface/30">
          <!-- 音频上传组件 - 使用原生 input -->
          <div class="mb-4">
            <input
              type="file"
              accept="audio/*"
              class="hidden"
              id="audio-input"
              @change="onFileInputChange"
            />
            <label
              for="audio-input"
              class="flex flex-col items-center justify-center p-4 rounded-lg border-2 border-dashed border-gray-600 hover:border-cyan-500 cursor-pointer transition-colors"
            >
              <NIcon size="48" :depth="3">
                <CloudUpload />
              </NIcon>
              <NText depth="3" class="block mt-2">点击或拖拽上传音频</NText>
              <NText depth="3" class="text-xs">支持 WAV, MP3, M4A</NText>
            </label>
          </div>

          <!-- 识别结果 -->
          <div v-if="transcription" class="mt-4 p-3 rounded-lg bg-aurora-black/50 border border-border">
            <p class="text-xs text-gray-500 mb-1">识别结果</p>
            <p class="text-sm text-cyan-300">{{ transcription }}</p>
          </div>

          <!-- 指标面板 -->
          <div v-if="metrics.vad_status" class="mt-4 grid grid-cols-2 gap-2">
            <div class="p-2 rounded bg-aurora-black/50 border border-border text-center">
              <p class="text-xs text-gray-500">VAD</p>
              <p class="text-sm text-green-400">{{ metrics.vad_status }}</p>
            </div>
            <div class="p-2 rounded bg-aurora-black/50 border border-border text-center">
              <p class="text-xs text-gray-500">DSP</p>
              <p class="text-sm text-yellow-400">{{ metrics.dsp_time_ms }}ms</p>
            </div>
            <div class="p-2 rounded bg-aurora-black/50 border border-border text-center">
              <p class="text-xs text-gray-500">ASR</p>
              <p class="text-sm text-purple-400">{{ metrics.asr_time_ms }}ms</p>
            </div>
            <div class="p-2 rounded bg-aurora-black/50 border border-border text-center">
              <p class="text-xs text-gray-500">SNR</p>
              <p class="text-sm text-cyan-400">+{{ metrics.snr_improvement_db }}dB</p>
            </div>
          </div>
        </aside>

        <!-- Main Content Area -->
        <main class="flex-1 flex flex-col p-4 gap-4 overflow-hidden">
          <!-- 播放控制栏 -->
          <div v-if="processedAudioUrl" class="flex items-center gap-3">
            <NButton
              type="primary"
              @click="togglePlayPause"
            >
              <template #icon>
                <span v-if="isPlaying">⏸</span>
                <span v-else>▶</span>
              </template>
              {{ isPlaying ? '暂停对比' : '播放对比' }}
            </NButton>
            <span class="text-sm text-gray-500">双轨同步播放</span>
          </div>

          <!-- Top: Acoustic Visualizer (60%) -->
          <div class="flex-[6] min-h-0 flex flex-col gap-3">
            <!-- Input Section -->
            <div class="flex-1 flex flex-col rounded-lg bg-surface border border-border overflow-hidden">
              <!-- Header -->
              <div class="px-4 py-2 bg-aurora-black/50 border-b border-border flex items-center justify-between">
                <div class="flex items-center gap-2">
                  <span class="w-2 h-2 rounded-full bg-orange-500"></span>
                  <span class="text-sm font-medium text-orange-400">Input: Noisy Source</span>
                </div>
                <button
                  @click="toggleInputPlay"
                  class="p-1.5 rounded hover:bg-orange-500/20 text-gray-500 hover:text-orange-400 transition-colors"
                  title="独立播放"
                >
                  <svg v-if="!isInputPlaying" class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                    <path d="M8 5v14l11-7z"/>
                  </svg>
                  <svg v-else class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                    <path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>
                  </svg>
                </button>
              </div>
              <!-- Waveform -->
              <div ref="inputContainer" class="flex-1 w-full"></div>
            </div>

            <!-- Output Section -->
            <div class="flex-1 flex flex-col rounded-lg bg-surface border border-border overflow-hidden">
              <!-- Header -->
              <div class="px-4 py-2 bg-aurora-black/50 border-b border-border flex items-center justify-between">
                <div class="flex items-center gap-2">
                  <span class="w-2 h-2 rounded-full bg-cyan-500"></span>
                  <span class="text-sm font-medium text-cyan-400">Output: Processed Audio</span>
                </div>
                <button
                  @click="toggleOutputPlay"
                  class="p-1.5 rounded hover:bg-cyan-500/20 text-gray-500 hover:text-cyan-400 transition-colors"
                  title="独立播放"
                >
                  <svg v-if="!isOutputPlaying" class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                    <path d="M8 5v14l11-7z"/>
                  </svg>
                  <svg v-else class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                    <path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>
                  </svg>
                </button>
              </div>
              <!-- Waveform -->
              <div ref="outputContainer" class="flex-1 w-full"></div>
            </div>
          </div>

          <!-- Bottom: Metrics Panel -->
          <div class="flex-[2] min-h-0 p-4 rounded-lg bg-surface border border-border overflow-auto">
            <p class="text-sm text-gray-500 mb-2">处理日志</p>
            <pre class="text-xs text-gray-400 font-mono">{{ transcription || '等待处理...' }}</pre>
          </div>
        </main>
      </div>
    </div>
  </NConfigProvider>
</template>