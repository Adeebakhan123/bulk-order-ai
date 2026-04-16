/**
 * ChatWindow.jsx
 *
 * Full chat interface connected to the WebSocket backend.
 *
 * Features:
 *  - Auto-scrolls to the latest message
 *  - Sends query on Enter (Shift+Enter = newline)
 *  - Streaming tokens render in real-time
 *  - Shows typing indicator while stream is initialising
 *  - Connection status badge in header
 *  - "New chat" clears history
 *  - Graceful empty state with example prompts
 */

import React, { useEffect, useRef, useState, useCallback } from 'react';
import {
  Send,
  Bot,
  RotateCcw,
  Wifi,
  WifiOff,
  ChevronRight,
} from 'lucide-react';
import { useChat } from '../hooks/useChat';
import { MessageBubble } from './MessageBubble';
import { StatusBadge } from './StatusBadge';

const EXAMPLE_PROMPTS = [
  'Show details for order ORD-10042',
  'What is the total amount on the latest invoice?',
  'List all orders from March 2024',
  'Compare delivery dates for orders from Supplier A',
];

export function ChatWindow() {
  const {
    messages,
    sendMessage,
    clearMessages,
    isStreaming,
    isConnected,
    error,
  } = useChat();

  const [input, setInput] = useState('');
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  /* Auto-scroll to bottom on new messages */
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  /* Auto-resize textarea */
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(
        textareaRef.current.scrollHeight,
        120
      )}px`;
    }
  }, [input]);

  const handleSend = useCallback(() => {
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    sendMessage(trimmed);
    setInput('');
  }, [input, isStreaming, sendMessage]);

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleExampleClick = (prompt) => {
    setInput(prompt);
    textareaRef.current?.focus();
  };

  const connStatus = isConnected ? 'connected' : 'disconnected';

  return (
    <div className="glass-card flex flex-col h-full overflow-hidden">
      {/* ── Header ── */}
      <div className="flex items-center justify-between px-5 py-3.5 border-b border-white/5 shrink-0">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-violet-500/20 to-sky-500/20 border border-white/10 flex items-center justify-center">
            <Bot size={16} className="text-violet-400" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-gray-100 leading-none">
              Order Assistant
            </h2>
            <p className="text-xs text-gray-600 mt-0.5">
              Powered by Claude + RAG
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <StatusBadge status={connStatus} />
          {messages.length > 0 && (
            <button
              id="clear-chat-btn"
              onClick={clearMessages}
              title="New conversation"
              className="p-1.5 rounded-lg text-gray-600 hover:text-gray-300 hover:bg-white/5 transition-all"
            >
              <RotateCcw size={14} />
            </button>
          )}
        </div>
      </div>

      {/* ── Messages ── */}
      <div className="flex-1 overflow-y-auto px-4 py-5 space-y-6">
        {messages.length === 0 ? (
          /* Empty state */
          <div className="flex flex-col items-center justify-center h-full gap-6 text-center animate-fade-up">
            <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-violet-500/20 to-sky-500/10 border border-white/10 flex items-center justify-center">
              <Bot size={28} className="text-violet-400" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-gray-200 mb-1">
                Ask anything about your orders
              </h3>
              <p className="text-xs text-gray-600 max-w-xs">
                Upload your order PDFs first, then ask natural language
                questions.
              </p>
            </div>

            {/* Example prompts */}
            <div className="grid grid-cols-1 gap-2 w-full max-w-sm">
              {EXAMPLE_PROMPTS.map((prompt, i) => (
                <button
                  key={i}
                  onClick={() => handleExampleClick(prompt)}
                  className="
                    flex items-center gap-2 px-3 py-2.5 rounded-xl
                    bg-white/[0.04] border border-white/5
                    hover:bg-white/[0.07] hover:border-violet-500/20
                    text-left text-xs text-gray-400 hover:text-gray-200
                    transition-all group
                  "
                >
                  <ChevronRight
                    size={12}
                    className="text-violet-500 shrink-0 group-hover:translate-x-0.5 transition-transform"
                  />
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          /* Message list */
          <>
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                role={msg.role}
                content={msg.content}
                sources={msg.sources}
                timestamp={msg.timestamp}
                isStreaming={msg.isStreaming}
                isError={msg.isError}
              />
            ))}

            {/* Typing indicator — shown when streaming started but first token not yet received */}
            {isStreaming &&
              messages[messages.length - 1]?.role === 'user' && (
                <MessageBubble
                  role="assistant"
                  content=""
                  isStreaming={true}
                />
              )}
          </>
        )}

        {/* Connection error banner */}
        {error && !isStreaming && (
          <div className="flex items-center gap-2 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-2.5 text-xs text-red-300 animate-fade-up">
            <WifiOff size={13} className="shrink-0" />
            {error}
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* ── Input bar ── */}
      <div className="shrink-0 px-4 py-3.5 border-t border-white/5">
        <div
          className={`
            flex items-end gap-2 rounded-xl px-3 py-2
            border transition-all duration-200
            ${
              isConnected
                ? 'border-white/10 bg-white/5 focus-within:border-violet-500/50 focus-within:bg-white/[0.07]'
                : 'border-red-500/20 bg-red-500/5'
            }
          `}
        >
          <textarea
            ref={textareaRef}
            id="chat-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              isConnected
                ? 'Ask about your orders… (Enter to send)'
                : 'Reconnecting to server…'
            }
            disabled={!isConnected || isStreaming}
            rows={1}
            className="
              flex-1 bg-transparent resize-none text-sm text-gray-200
              placeholder-gray-600 focus:outline-none
              disabled:opacity-50 max-h-[120px]
            "
          />

          <button
            id="chat-send-btn"
            onClick={handleSend}
            disabled={!input.trim() || isStreaming || !isConnected}
            className="
              shrink-0 w-8 h-8 rounded-lg flex items-center justify-center
              bg-gradient-to-br from-violet-600 to-purple-700
              hover:from-violet-500 hover:to-purple-600
              disabled:opacity-40 disabled:cursor-not-allowed
              transition-all duration-200 shadow-md shadow-violet-900/40
            "
            aria-label="Send message"
          >
            <Send size={14} className="text-white" />
          </button>
        </div>

        <p className="text-center text-[10px] text-gray-700 mt-2">
          Shift+Enter for newline · Sources cited automatically
        </p>
      </div>
    </div>
  );
}
