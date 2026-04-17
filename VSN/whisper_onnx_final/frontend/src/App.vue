<script setup>
import { ref, onMounted, onUnmounted, nextTick } from 'vue'
import WaveSurfer from 'wavesurfer.js'
import SpectrogramPlugin from 'wavesurfer.js/dist/plugins/spectrogram.js'

// ================= 状态管理 =================
const audioFile = ref(null)
const audioFileName = ref('')
const audioFileSize = ref('')
const isProcessing = ref(false)
const isPlaying = ref(false)

// API 响应数据
const transcription = ref('')
const processedAudioUrl = ref('')
const metrics = ref({
  vad_status: '',
  dsp_time_ms: 0,
  asr_time_ms: 0
})

// Wavesurfer 实例
let wavesurferInput = null
let wavesurferOutput = null

// DOM 引用
const inputContainer = ref(null)
const outputContainer = ref(null)

// ================= 工具函数 =================
function formatFileSize(bytes) {
  if (bytes === 0) return '0 B'
  const k = 1024
  const sizes = ['B', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i]
}

function formatTime(seconds) {
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  return `${mins}:${secs.toString().padStart(2, '0')}`
}

// ================= 文件选择 =================
function handleFileSelect(event) {
  const file = event.target.files[0]
  if (!file) return

  audioFile.value = file
  audioFileName.value = file.name
  audioFileSize.value = formatFileSize(file.size)

  // 加载到 input wavesurfer
  if (wavesurferInput) {
    const url = URL.createObjectURL(file)
    wavesurferInput.load(url)
  }
}

function handleDrop(event) {
  event.preventDefault()
  const file = event.dataTransfer.files[0]
  if (file && file.type.startsWith('audio/')) {
    audioFile.value = file
    audioFileName.value = file.name
    audioFileSize.value = formatFileSize(file.size)

    if (wavesurferInput) {
      const url = URL.createObjectURL(file)
      wavesurferInput.load(url)
    }
  }
}

function handleDragOver(event) {
  event.preventDefault()
}

// ================= API 调用 =================
async function processAudio() {
  if (!audioFile.value) return

  isProcessing.value = true

  try {
    const formData = new FormData()
    formData.append('file', audioFile.value)

    const response = await fetch('http://localhost:8000/api/transcribe', {
      method: 'POST',
      body: formData
    })

    const data = await response.json()

    if (data.status === 'success') {
      processedAudioUrl.value = data.processed_audio_url
      transcription.value = data.transcription
      metrics.value = data.metrics

      // 加载处理后的音频到 output wavesurfer
      await nextTick()
      if (wavesurferOutput) {
        wavesurferOutput.load(processedAudioUrl.value)
      }
    }
  } catch (error) {
    console.error('API 调用失败:', error)
    alert('请求失败，请检查后端服务是否运行')
  } finally {
    isProcessing.value = false
  }
}

// ================= 播放控制 =================
function togglePlayPause() {
  if (!wavesurferInput || !wavesurferOutput) return

  if (isPlaying.value) {
    wavesurferInput.pause()
    wavesurferOutput.pause()
  } else {
    wavesurferInput.play()
    wavesurferOutput.play()
  }
}

function syncPlayPause(ws, otherWs) {
  ws.on('play', () => {
    otherWs.play()
    isPlaying.value = true
  })
  ws.on('pause', () => {
    otherWs.pause()
    isPlaying.value = false
  })
}

function syncSeek(ws, otherWs) {
  ws.on('seek', (relativeTime) => {
    otherWs.seekTo(relativeTime)
  })
}

// ================= 初始化 Wavesurfer =================
function initWavesurfers() {
  if (!inputContainer.value || !outputContainer.value) return

  // Input Wavesurfer (带噪音频) - 红色调
  wavesurferInput = WaveSurfer.create({
    container: inputContainer.value,
    waveColor: '#f87171',
    progressColor: '#ef4444',
    cursorColor: '#ffffff',
    barWidth: 2,
    barGap: 1,
    height: 180,
    normalize: true,
    plugins: [
      SpectrogramPlugin.create({
        container: inputContainer.value,
        labels: true,
        height: 100,
        colorMap: [
          [0, 0, 0, 0],
          [35, 30, 30, 1],
          [55, 50, 50, 1],
          [75, 70, 70, 1],
          [95, 90, 90, 1],
          [115, 110, 110, 1],
          [135, 130, 130, 1],
          [155, 150, 150, 1],
          [175, 170, 170, 1],
          [195, 190, 190, 1],
          [215, 210, 210, 1],
          [235, 230, 230, 1],
          [255, 250, 250, 1],
        ]
      })
    ]
  })

  // Output Wavesurfer (降噪音频) - 青色调
  wavesurferOutput = WaveSurfer.create({
    container: outputContainer.value,
    waveColor: '#22d3ee',
    progressColor: '#06b6d4',
    cursorColor: '#ffffff',
    barWidth: 2,
    barGap: 1,
    height: 180,
    normalize: true,
    plugins: [
      SpectrogramPlugin.create({
        container: outputContainer.value,
        labels: true,
        height: 100,
        colorMap: [
          [0, 0, 0, 0],
          [35, 30, 30, 1],
          [55, 50, 50, 1],
          [75, 70, 70, 1],
          [95, 90, 90, 1],
          [115, 110, 110, 1],
          [135, 130, 130, 1],
          [155, 150, 150, 1],
          [175, 170, 170, 1],
          [195, 190, 190, 1],
          [215, 210, 210, 1],
          [235, 230, 230, 1],
          [255, 250, 250, 1],
        ]
      })
    ]
  })

  // 同步事件绑定
  syncPlayPause(wavesurferInput, wavesurferOutput)
  syncPlayPause(wavesurferOutput, wavesurferInput)
  syncSeek(wavesurferInput, wavesurferOutput)
  syncSeek(wavesurferOutput, wavesurferInput)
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
  <div class="min-h-screen bg-gray-950 text-gray-200 font-sans">
    <!-- 主布局 -->
    <div class="flex h-screen">
      <!-- 左侧栏 (30%) -->
      <div class="w-[30%] flex flex-col p-6 bg-gray-900/50 border-r border-gray-800">
        <!-- 头部标题 -->
        <div class="mb-8">
          <h1 class="text-2xl font-bold bg-gradient-to-r from-cyan-400 to-blue-500 bg-clip-text text-transparent">
            VSN | 智能语音降噪与识别引擎
          </h1>
          <p class="text-sm text-gray-500 mt-1">Voice Signal Noise Removal & Recognition</p>
        </div>

        <!-- 音频上传区 -->
        <div
          class="flex-1 flex flex-col justify-center p-6 mb-6 rounded-xl border-2 border-dashed border-gray-700 hover:border-cyan-500/50 transition-all cursor-pointer bg-gray-900/30"
          @drop="handleDrop"
          @dragover="handleDragOver"
          @click="$refs.fileInput.click()"
        >
          <input
            ref="fileInput"
            type="file"
            accept="audio/*"
            class="hidden"
            @change="handleFileSelect"
          />
          <div v-if="!audioFile" class="text-center">
            <svg class="w-12 h-12 mx-auto mb-3 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M9 19V6l12-3v13M9 19c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2z"/>
            </svg>
            <p class="text-gray-400">点击或拖拽上传音频文件</p>
            <p class="text-xs text-gray-600 mt-1">支持 WAV, MP3, M4A 格式</p>
          </div>
          <div v-else class="text-center">
            <svg class="w-12 h-12 mx-auto mb-3 text-cyan-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M9 19V6l12-3v13"/>
            </svg>
            <p class="text-cyan-400 font-medium">{{ audioFileName }}</p>
            <p class="text-xs text-gray-500 mt-1">{{ audioFileSize }}</p>
          </div>
        </div>

        <!-- 主操作按钮 -->
        <button
          @click="processAudio"
          :disabled="!audioFile || isProcessing"
          class="w-full py-4 rounded-xl font-semibold text-lg transition-all duration-300 flex items-center justify-center gap-2"
          :class="!audioFile || isProcessing
            ? 'bg-gray-700 text-gray-500 cursor-not-allowed'
            : 'bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white shadow-lg shadow-cyan-500/20'"
        >
          <svg v-if="isProcessing" class="w-5 h-5 animate-spin" fill="none" viewBox="0 0 24 24">
            <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
            <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
          </svg>
          <span>{{ isProcessing ? '云端引擎处理中...' : '执行智能降噪与识别' }}</span>
        </button>

        <!-- 识别结果区 -->
        <div v-if="transcription" class="mt-6 p-4 rounded-xl bg-gray-800/50 border border-cyan-500/30 shadow-lg shadow-cyan-500/10">
          <p class="text-xs text-gray-500 uppercase tracking-wider mb-2">识别结果</p>
          <p class="text-xl font-medium text-cyan-100 leading-relaxed">{{ transcription }}</p>
        </div>

        <!-- 系统指标面板 -->
        <div v-if="metrics.vad_status" class="mt-4 grid grid-cols-3 gap-3">
          <div class="p-3 rounded-lg bg-gray-800/50 border border-gray-700 text-center">
            <p class="text-xs text-gray-500 uppercase">VAD</p>
            <p class="text-sm text-green-400 font-medium">{{ metrics.vad_status }}</p>
          </div>
          <div class="p-3 rounded-lg bg-gray-800/50 border border-gray-700 text-center">
            <p class="text-xs text-gray-500 uppercase">DSP</p>
            <p class="text-sm text-yellow-400 font-medium">{{ metrics.dsp_time_ms }} ms</p>
          </div>
          <div class="p-3 rounded-lg bg-gray-800/50 border border-gray-700 text-center">
            <p class="text-xs text-gray-500 uppercase">ASR</p>
            <p class="text-sm text-purple-400 font-medium">{{ metrics.asr_time_ms }} ms</p>
          </div>
        </div>
      </div>

      <!-- 右侧栏 (70%) -->
      <div class="w-[70%] flex flex-col p-6 bg-gray-950">
        <!-- 播放控制按钮 -->
        <div class="flex justify-between items-center mb-4">
          <h2 class="text-lg font-semibold text-gray-300">声学双轨可视化对比</h2>
          <button
            @click="togglePlayPause"
            :disabled="!processedAudioUrl"
            class="px-6 py-2 rounded-lg font-medium transition-all flex items-center gap-2"
            :class="!processedAudioUrl
              ? 'bg-gray-800 text-gray-600 cursor-not-allowed'
              : isPlaying
                ? 'bg-red-600/20 text-red-400 hover:bg-red-600/30'
                : 'bg-cyan-600/20 text-cyan-400 hover:bg-cyan-600/30'"
          >
            <svg v-if="!isPlaying" class="w-5 h-5" fill="currentColor" viewBox="0 0 24 24">
              <path d="M8 5v14l11-7z"/>
            </svg>
            <svg v-else class="w-5 h-5" fill="currentColor" viewBox="0 0 24 24">
              <path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>
            </svg>
            {{ isPlaying ? '暂停' : '播放对比' }}
          </button>
        </div>

        <!-- 上轨: 输入信号 -->
        <div class="flex-1 flex flex-col mb-4 rounded-xl bg-gray-900/50 border border-gray-800 overflow-hidden">
          <div class="px-4 py-2 bg-gray-800/50 border-b border-gray-700 flex items-center gap-2">
            <span class="w-2 h-2 rounded-full bg-red-500"></span>
            <span class="text-sm font-medium text-red-400">Input: Noisy Signal (带噪原始音频)</span>
          </div>
          <div ref="inputContainer" class="flex-1 w-full"></div>
        </div>

        <!-- 下轨: 输出信号 -->
        <div class="flex-1 flex flex-col rounded-xl bg-gray-900/50 border border-gray-800 overflow-hidden">
          <div class="px-4 py-2 bg-gray-800/50 border-b border-gray-700 flex items-center gap-2">
            <span class="w-2 h-2 rounded-full bg-cyan-500"></span>
            <span class="text-sm font-medium text-cyan-400">Output: Purified Signal (降噪纯净音频)</span>
          </div>
          <div ref="outputContainer" class="flex-1 w-full"></div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
/* 科技感阴影效果 */
.shadow-cyan-500\/20 {
  box-shadow: 0 0 30px -5px rgba(6, 182, 212, 0.2);
}

.shadow-cyan-500\/10 {
  box-shadow: 0 0 20px -5px rgba(6, 182, 212, 0.1);
}

/* 自定义滚动条 */
::-webkit-scrollbar {
  width: 6px;
  height: 6px;
}

::-webkit-scrollbar-track {
  background: #1f2937;
}

::-webkit-scrollbar-thumb {
  background: #374151;
  border-radius: 3px;
}

::-webkit-scrollbar-thumb:hover {
  background: #4b5563;
}
</style>
