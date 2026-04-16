/**
 * StatusBadge.jsx
 *
 * Shows the current ingestion / connection status with an animated indicator.
 *
 * Variants:
 *   idle        — grey  "No documents indexed"
 *   uploading   — blue  "Uploading…"
 *   processing  — amber "Processing N / M files"
 *   done        — green "Ready to query"
 *   error       — red   "Error"
 *   connected   — green dot (WebSocket)
 *   disconnected— red   dot
 */

import React from 'react';

const VARIANTS = {
  idle: {
    dot: 'bg-gray-500',
    text: 'text-gray-400',
    ring: 'ring-gray-500/20',
    bg: 'bg-gray-500/10',
    label: 'No files indexed',
    pulse: false,
  },
  uploading: {
    dot: 'bg-sky-400',
    text: 'text-sky-300',
    ring: 'ring-sky-400/20',
    bg: 'bg-sky-400/10',
    label: 'Uploading…',
    pulse: true,
  },
  processing: {
    dot: 'bg-amber-400',
    text: 'text-amber-300',
    ring: 'ring-amber-400/20',
    bg: 'bg-amber-400/10',
    label: 'Processing…',
    pulse: true,
  },
  done: {
    dot: 'bg-emerald-400',
    text: 'text-emerald-300',
    ring: 'ring-emerald-400/20',
    bg: 'bg-emerald-400/10',
    label: 'Ready to query',
    pulse: false,
  },
  error: {
    dot: 'bg-red-400',
    text: 'text-red-300',
    ring: 'ring-red-400/20',
    bg: 'bg-red-400/10',
    label: 'Error',
    pulse: false,
  },
  connected: {
    dot: 'bg-emerald-400',
    text: 'text-emerald-300',
    ring: 'ring-emerald-400/20',
    bg: 'bg-emerald-400/10',
    label: 'Connected',
    pulse: false,
  },
  disconnected: {
    dot: 'bg-red-400',
    text: 'text-red-300',
    ring: 'ring-red-400/20',
    bg: 'bg-red-400/10',
    label: 'Disconnected',
    pulse: false,
  },
};

/**
 * @param {Object}  props
 * @param {'idle'|'uploading'|'processing'|'done'|'error'|'connected'|'disconnected'} props.status
 * @param {string}  [props.label]   - Override the default label
 * @param {string}  [props.className]
 */
export function StatusBadge({ status = 'idle', label, className = '' }) {
  const v = VARIANTS[status] ?? VARIANTS.idle;
  const displayLabel = label ?? v.label;

  return (
    <span
      className={`
        inline-flex items-center gap-1.5 px-2.5 py-1
        text-xs font-medium rounded-full
        ring-1 ${v.ring} ${v.bg} ${v.text}
        ${className}
      `}
    >
      {/* Status dot */}
      <span className="relative flex h-2 w-2 shrink-0">
        {v.pulse && (
          <span
            className={`absolute inline-flex h-full w-full rounded-full ${v.dot} opacity-60 animate-ping`}
          />
        )}
        <span
          className={`relative inline-flex h-2 w-2 rounded-full ${v.dot} ${
            !v.pulse ? 'status-dot-pulse' : ''
          }`}
        />
      </span>
      {displayLabel}
    </span>
  );
}
