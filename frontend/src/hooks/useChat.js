/**
 * useChat.js
 *
 * Custom hook for WebSocket-based streaming chat.
 *
 * Features:
 *  - Connects to /ws/chat/{session_id} on mount
 *  - Auto-reconnects on unexpected disconnection (up to 5 times)
 *  - Streams tokens into a live "streaming" message
 *  - Finalises message on "done" frame, extracting sources
 *  - Exposes sendMessage(query, filters?), messages, isStreaming, error
 */

import { useState, useEffect, useRef, useCallback } from 'react';

// Derive WebSocket base from the current page host so Vite proxy works in dev
// (Vite proxies ws://localhost:5173/ws → ws://127.0.0.1:8000)
// Override with VITE_WS_BASE_URL env var in production.
const _proto = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const _host  = typeof window !== 'undefined' ? window.location.host : 'localhost:8000';
const WS_BASE = import.meta.env.VITE_WS_BASE_URL ?? `${_proto}//${_host}`;
const MAX_RECONNECTS = 5;
const RECONNECT_DELAY_MS = 2000;

let _sessionCounter = 0;
/** Generate a stable session ID once per hook instance */
function generateSessionId() {
  _sessionCounter += 1;
  return `session-${Date.now()}-${_sessionCounter}`;
}

export function useChat() {
  const sessionIdRef = useRef(generateSessionId());
  const [messages, setMessages] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [error, setError] = useState(null);

  const wsRef = useRef(null);
  const reconnectCountRef = useRef(0);
  const reconnectTimerRef = useRef(null);
  const streamingIdRef = useRef(null); // ID of the in-progress AI message

  /** Append or update a message in state */
  const upsertMessage = useCallback((msg) => {
    setMessages((prev) => {
      const idx = prev.findIndex((m) => m.id === msg.id);
      if (idx === -1) return [...prev, msg];
      const next = [...prev];
      next[idx] = { ...next[idx], ...msg };
      return next;
    });
  }, []);

  const connect = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState <= 1) return; // already open/connecting

    const url = `${WS_BASE}/ws/chat/${sessionIdRef.current}`;
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
      setIsConnected(true);
      setError(null);
      reconnectCountRef.current = 0;
      console.log('[useChat] WebSocket connected:', url);
    };

    ws.onmessage = (event) => {
      let frame;
      try {
        frame = JSON.parse(event.data);
      } catch {
        console.warn('[useChat] non-JSON frame:', event.data);
        return;
      }

      const { type, data, sources, message: errMsg } = frame;

      if (type === 'token') {
        // Append token to the streaming message
        setMessages((prev) => {
          const streamId = streamingIdRef.current;
          if (!streamId) {
            // Start a new streaming AI bubble
            const newId = `ai-${Date.now()}`;
            streamingIdRef.current = newId;
            return [
              ...prev,
              {
                id: newId,
                role: 'assistant',
                content: data || '',
                sources: [],
                timestamp: new Date(),
                isStreaming: true,
              },
            ];
          }
          // Append to existing bubble
          const idx = prev.findIndex((m) => m.id === streamId);
          if (idx === -1) return prev;
          const next = [...prev];
          next[idx] = {
            ...next[idx],
            content: next[idx].content + (data || ''),
          };
          return next;
        });
      } else if (type === 'done') {
        // Finalise streaming message
        const streamId = streamingIdRef.current;
        if (streamId) {
          setMessages((prev) => {
            const idx = prev.findIndex((m) => m.id === streamId);
            if (idx === -1) return prev;
            const next = [...prev];
            next[idx] = {
              ...next[idx],
              sources: sources || [],
              isStreaming: false,
            };
            return next;
          });
          streamingIdRef.current = null;
        }
        setIsStreaming(false);
      } else if (type === 'error') {
        const streamId = streamingIdRef.current;
        if (streamId) {
          setMessages((prev) => {
            const idx = prev.findIndex((m) => m.id === streamId);
            if (idx === -1) return prev;
            const next = [...prev];
            next[idx] = {
              ...next[idx],
              content:
                next[idx].content ||
                (errMsg ? `Error: ${errMsg}` : 'An error occurred.'),
              isStreaming: false,
              isError: true,
            };
            return next;
          });
          streamingIdRef.current = null;
        } else {
          // No streaming message — add a standalone error bubble
          upsertMessage({
            id: `err-${Date.now()}`,
            role: 'assistant',
            content: errMsg || 'An error occurred.',
            sources: [],
            timestamp: new Date(),
            isError: true,
            isStreaming: false,
          });
        }
        setIsStreaming(false);
        setError(errMsg || 'An error occurred.');
      }
    };

    ws.onclose = (event) => {
      setIsConnected(false);
      setIsStreaming(false);
      streamingIdRef.current = null;

      if (!event.wasClean && reconnectCountRef.current < MAX_RECONNECTS) {
        reconnectCountRef.current += 1;
        console.warn(
          `[useChat] Connection lost. Reconnecting in ${RECONNECT_DELAY_MS}ms (attempt ${reconnectCountRef.current}/${MAX_RECONNECTS})...`
        );
        reconnectTimerRef.current = setTimeout(connect, RECONNECT_DELAY_MS);
      } else if (reconnectCountRef.current >= MAX_RECONNECTS) {
        setError('Connection lost. Please refresh the page.');
      }
    };

    ws.onerror = (err) => {
      console.error('[useChat] WebSocket error:', err);
    };
  }, [upsertMessage]);

  // Connect on mount, cleanup on unmount
  useEffect(() => {
    connect();
    return () => {
      clearTimeout(reconnectTimerRef.current);
      if (wsRef.current) {
        wsRef.current.onclose = null; // prevent reconnect loop on intentional close
        wsRef.current.close();
      }
    };
  }, [connect]);

  /**
   * Send a query to the backend via WebSocket.
   * @param {string} query
   * @param {Object} [filters={}]
   */
  const sendMessage = useCallback(
    (query, filters = {}) => {
      const trimmed = query.trim();
      if (!trimmed) return;

      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        setError('Not connected to server. Reconnecting...');
        connect();
        return;
      }

      // Add user bubble immediately
      upsertMessage({
        id: `user-${Date.now()}`,
        role: 'user',
        content: trimmed,
        sources: [],
        timestamp: new Date(),
        isStreaming: false,
      });

      setIsStreaming(true);
      setError(null);
      streamingIdRef.current = null; // will be set on first token

      wsRef.current.send(JSON.stringify({ query: trimmed, filters }));
    },
    [connect, upsertMessage]
  );

  /** Clear all messages (new conversation) */
  const clearMessages = useCallback(() => {
    setMessages([]);
    setError(null);
    // Generate a new session ID so history context is fresh
    sessionIdRef.current = generateSessionId();
    // Reconnect with new session
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.close();
    }
    setTimeout(connect, 100);
  }, [connect]);

  return {
    messages,
    sendMessage,
    clearMessages,
    isStreaming,
    isConnected,
    error,
    sessionId: sessionIdRef.current,
  };
}
