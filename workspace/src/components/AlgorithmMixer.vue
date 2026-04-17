<script setup lang="ts">
import { ref } from 'vue'

interface Algorithm {
  id: string
  name: string
  type: 'DSP' | 'AI' | 'Hybrid'
  icon: string
  isSOTA?: boolean
}

const algorithms = ref<Algorithm[]>([
  { id: 'baseline', name: '原始带噪 (Baseline)', type: 'DSP', icon: '⚠️' },
  { id: 'spectral', name: '谱减法 (Spectral)', type: 'DSP', icon: '📉' },
  { id: 'wiener', name: '维纳滤波 (Wiener)', type: 'DSP', icon: '🔊' },
  { id: 'wavelet', name: '小波去噪 (Wavelet)', type: 'DSP', icon: '🌊' },
  { id: 'deepfilternet', name: 'DeepFilterNet (AI)', type: 'AI', icon: '🤖' },
  { id: 'sota', name: '自研 SOTA (Hybrid)', type: 'Hybrid', icon: '🚀', isSOTA: true },
])

const selectedId = ref<string>('baseline')

const selectAlgorithm = (id: string) => {
  selectedId.value = id
}
</script>

<template>
  <div class="h-full bg-surface border-r border-border flex flex-col">
    <!-- Header -->
    <div class="px-4 py-5 border-b border-border">
      <h2 class="text-sm font-semibold text-gray-400 uppercase tracking-wider">
        Algorithm Mixer
      </h2>
      <p class="text-xs text-gray-500 mt-1">选择降噪算法</p>
    </div>

    <!-- Algorithm List -->
    <div class="flex-1 py-2">
      <button
        v-for="algo in algorithms"
        :key="algo.id"
        @click="selectAlgorithm(algo.id)"
        class="w-full px-4 py-3 flex items-center gap-3 text-left transition-all duration-200 relative"
        :class="[
          selectedId === algo.id
            ? 'bg-aurora-black'
            : 'hover:bg-aurora-black/50'
        ]"
      >
        <!-- Left border indicator -->
        <div
          class="absolute left-0 top-0 bottom-0 w-[3px] transition-colors duration-200"
          :class="[
            selectedId === algo.id
              ? algo.isSOTA ? 'bg-sota-green' : 'bg-tech-blue'
              : 'bg-transparent'
          ]"
        ></div>

        <!-- Icon -->
        <span class="text-lg">{{ algo.icon }}</span>

        <!-- Content -->
        <div class="flex-1 min-w-0">
          <div
            class="text-sm font-medium transition-colors duration-200"
            :class="[
              selectedId === algo.id
                ? algo.isSOTA ? 'text-sota-green' : 'text-tech-blue'
                : 'text-gray-300'
            ]"
          >
            {{ algo.name }}
          </div>
          <div class="text-xs text-gray-500 mt-0.5">
            {{ algo.type }}
          </div>
        </div>

        <!-- SOTA Badge -->
        <span
          v-if="algo.isSOTA"
          class="px-2 py-0.5 text-[10px] font-semibold rounded bg-sota-green/20 text-sota-green"
        >
          SOTA
        </span>
      </button>
    </div>

    <!-- Footer Info -->
    <div class="px-4 py-3 border-t border-border">
      <div class="text-xs text-gray-500">
        <span class="text-tech-blue">●</span> DSP 算法
        <span class="ml-3 text-purple-400">●</span> AI 模型
        <span class="ml-3 text-sota-green">●</span> 自研
      </div>
    </div>
  </div>
</template>
