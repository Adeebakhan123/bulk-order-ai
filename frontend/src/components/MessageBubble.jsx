/**
 * MessageBubble.jsx
 *
 * Renders a single chat message — user or assistant.
 *
 * Features:
 *  - User: right-aligned, purple gradient bubble
 *  - Assistant: left-aligned, glass card with react-markdown rendering
 *  - Timestamp shown on hover
 *  - Collapsible "Sources" section listing cited filenames
 *  - Typing indicator (3 animated dots) while isStreaming=true
 *  - Error state with red tint
 */

import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { ChevronDown, ChevronUp, FileText, AlertCircle } from 'lucide-react';

/**
 * Format timestamp as HH:MM
 */
function formatTime(date) {
  if (!date) return '';
  const d = date instanceof Date ? date : new Date(date);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

/** Three bouncing dots typing indicator */
function TypingIndicator() {
  return (
    <div className="flex items-center gap-1.5 px-1 py-2">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="typing-dot w-2 h-2 rounded-full bg-violet-400"
          style={{ animationDelay: `${-0.32 + i * 0.16}s` }}
        />
      ))}
    </div>
  );
}

/** Collapsible sources list */
function SourcesSection({ sources }) {
  const [open, setOpen] = useState(false);
  if (!sources || sources.length === 0) return null;

  return (
    <div className="mt-3 border-t border-white/5 pt-3">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1.5 text-xs text-violet-400 hover:text-violet-300 transition-colors"
      >
        <FileText size={12} />
        <span>{sources.length} source{sources.length !== 1 ? 's' : ''}</span>
        {open ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
      </button>

      {open && (
        <ul className="mt-2 space-y-1 animate-fade-up">
          {sources.map((src, i) => (
            <li
              key={i}
              className="flex items-center gap-2 text-xs text-gray-400 bg-white/5 rounded-md px-2 py-1.5"
            >
              <FileText size={11} className="text-violet-400 shrink-0" />
              <span className="truncate font-mono">{src}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/**
 * @param {Object}  props
 * @param {'user'|'assistant'} props.role
 * @param {string}  props.content
 * @param {string[]} [props.sources]
 * @param {Date}    [props.timestamp]
 * @param {boolean} [props.isStreaming]
 * @param {boolean} [props.isError]
 */
export function MessageBubble({
  role,
  content,
  sources = [],
  timestamp,
  isStreaming = false,
  isError = false,
}) {
  const isUser = role === 'user';

  return (
    <div
      className={`group flex items-end gap-2 animate-fade-up ${
        isUser ? 'flex-row-reverse' : 'flex-row'
      }`}
    >
      {/* Avatar */}
      <div
        className={`
          shrink-0 w-7 h-7 rounded-full flex items-center justify-center text-[11px] font-bold
          ${isUser
            ? 'bg-gradient-to-br from-violet-500 to-purple-700 text-white'
            : isError
              ? 'bg-red-500/20 text-red-400 border border-red-500/30'
              : 'bg-gradient-to-br from-sky-500/20 to-violet-500/20 text-sky-300 border border-white/10'
          }
        `}
      >
        {isUser ? 'U' : isError ? <AlertCircle size={13} /> : 'AI'}
      </div>

      {/* Bubble */}
      <div
        className={`
          relative max-w-[82%] rounded-2xl px-4 py-3 text-sm leading-relaxed
          ${isUser
            ? 'bg-gradient-to-br from-violet-600 to-purple-700 text-white rounded-br-sm shadow-lg shadow-violet-900/30'
            : isError
              ? 'glass-card border-red-500/20 text-red-200 rounded-bl-sm'
              : 'glass-card text-gray-200 rounded-bl-sm'
          }
        `}
      >
        {/* Content */}
        {isUser ? (
          <p className="whitespace-pre-wrap">{content}</p>
        ) : isStreaming && !content ? (
          <TypingIndicator />
        ) : (
          <>
            <div className="markdown-body">
              <ReactMarkdown>{content}</ReactMarkdown>
            </div>
            {isStreaming && (
              <span className="inline-block w-0.5 h-4 bg-violet-400 animate-pulse ml-0.5 align-text-bottom" />
            )}
            <SourcesSection sources={sources} />
          </>
        )}

        {/* Timestamp (visible on group hover) */}
        {timestamp && (
          <span
            className={`
              absolute -bottom-5 text-[10px] text-gray-600
              opacity-0 group-hover:opacity-100 transition-opacity whitespace-nowrap
              ${isUser ? 'right-1' : 'left-1'}
            `}
          >
            {formatTime(timestamp)}
          </span>
        )}
      </div>
    </div>
  );
}
