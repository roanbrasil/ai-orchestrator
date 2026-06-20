import React, { useState, useRef, useEffect } from 'react';
import './App.css';

const GATEWAY_URL = process.env.REACT_APP_GATEWAY_URL || 'http://localhost:8100';
const ACCESS_TOKEN = process.env.REACT_APP_ACCESS_TOKEN || '';

const DOMAIN_COLORS = {
  financas: '#4fa3e3',
  rh: '#4ade80',
  estoque: '#facc15',
  vendas: '#fb923c',
};

function DomainBadge({ domain }) {
  return (
    <span style={{
      background: DOMAIN_COLORS[domain] || '#64748b',
      color: '#000',
      padding: '2px 8px',
      borderRadius: 4,
      fontSize: 11,
      fontWeight: 700,
      marginRight: 4,
      fontFamily: 'monospace',
    }}>
      {domain}
    </span>
  );
}

function Message({ msg }) {
  if (msg.role === 'user') {
    return (
      <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 12 }}>
        <div style={{ background: '#1e2d3d', color: '#e2e8f0', padding: '10px 14px',
          borderRadius: 12, maxWidth: '70%', fontSize: 14, lineHeight: 1.6 }}>
          {msg.content}
        </div>
      </div>
    );
  }

  return (
    <div style={{ marginBottom: 16 }}>
      {msg.domains && msg.domains.length > 0 && (
        <div style={{ marginBottom: 6, display: 'flex', alignItems: 'center', gap: 4 }}>
          <span style={{ color: '#64748b', fontSize: 11 }}>roteado para:</span>
          {msg.domains.map(d => <DomainBadge key={d} domain={d} />)}
          <span style={{ color: '#64748b', fontSize: 11 }}>via {msg.method}</span>
        </div>
      )}
      <div style={{ background: '#0d1117', border: '1px solid #1e2d3d', color: '#e2e8f0',
        padding: '12px 16px', borderRadius: 12, fontSize: 14, lineHeight: 1.8,
        whiteSpace: 'pre-wrap' }}>
        {msg.content || <span style={{ color: '#64748b', fontStyle: 'italic' }}>pensando...</span>}
      </div>
      {msg.traces && msg.traces.length > 0 && (
        <details style={{ marginTop: 6 }}>
          <summary style={{ color: '#64748b', fontSize: 11, cursor: 'pointer' }}>
            {msg.traces.length} tool calls
          </summary>
          <div style={{ fontFamily: 'monospace', fontSize: 11, color: '#94a3b8',
            padding: '6px 10px', background: '#0a0a0a', borderRadius: 4, marginTop: 4 }}>
            {msg.traces.map((t, i) => (
              <div key={i}>{t.domain && `[${t.domain}] `}{t.tool}({JSON.stringify(t.args)})</div>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  async function sendMessage() {
    if (!input.trim() || loading) return;
    const query = input.trim();
    setInput('');
    setMessages(prev => [...prev, { role: 'user', content: query }]);
    setLoading(true);

    const assistantIdx = messages.length + 1;
    setMessages(prev => [...prev, { role: 'assistant', content: '', domains: [], method: '', traces: [] }]);

    try {
      const resp = await fetch(`${GATEWAY_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${ACCESS_TOKEN}` },
        body: JSON.stringify({ query }),
      });

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = decoder.decode(value);
        for (const line of chunk.split('\n')) {
          if (!line.startsWith('data: ')) continue;
          const event = JSON.parse(line.slice(6));

          setMessages(prev => {
            const updated = [...prev];
            const last = { ...updated[updated.length - 1] };

            if (event.type === 'route') {
              last.domains = event.domains;
              last.method = event.method;
            } else if (event.type === 'agent') {
              // agent done event — update status indicator
            } else if (event.type === 'final') {
              last.content = event.answer;
              last.traces = event.traces || [];
            }
            updated[updated.length - 1] = last;
            return updated;
          });
        }
      }
    } catch (err) {
      setMessages(prev => {
        const updated = [...prev];
        updated[updated.length - 1] = { role: 'assistant', content: `Erro: ${err.message}`, domains: [] };
        return updated;
      });
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ minHeight: '100vh', background: '#080c10', display: 'flex',
      flexDirection: 'column', fontFamily: "'JetBrains Mono', monospace" }}>
      <header style={{ borderBottom: '1px solid #1e2d3d', padding: '16px 24px',
        display: 'flex', alignItems: 'center', gap: 12 }}>
        <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#4ade80' }} />
        <span style={{ color: '#e2e8f0', fontWeight: 700, fontSize: 15 }}>AI-Orchestrator</span>
        <span style={{ color: '#64748b', fontSize: 11 }}>on-premise · zero cloud</span>
      </header>

      <div style={{ flex: 1, overflowY: 'auto', padding: '24px', maxWidth: 900, margin: '0 auto', width: '100%' }}>
        {messages.length === 0 && (
          <div style={{ textAlign: 'center', color: '#334155', marginTop: 80 }}>
            <div style={{ fontSize: 32, marginBottom: 12 }}>⬡</div>
            <div style={{ fontSize: 14 }}>Faça uma pergunta sobre Finanças, RH, Estoque ou Vendas</div>
            <div style={{ fontSize: 12, marginTop: 8, color: '#1e2d3d' }}>
              ex: "qual foi o faturamento do mês?" · "a Ana tem férias?" · "estoque do SKU-001"
            </div>
          </div>
        )}
        {messages.map((msg, i) => <Message key={i} msg={msg} />)}
        <div ref={bottomRef} />
      </div>

      <div style={{ borderTop: '1px solid #1e2d3d', padding: 16, background: '#0d1117' }}>
        <div style={{ maxWidth: 900, margin: '0 auto', display: 'flex', gap: 8 }}>
          <input
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && sendMessage()}
            placeholder="Faça uma pergunta corporativa..."
            disabled={loading}
            style={{ flex: 1, background: '#0a0a0a', border: '1px solid #1e2d3d',
              color: '#e2e8f0', padding: '10px 14px', borderRadius: 8, fontSize: 14,
              fontFamily: 'inherit', outline: 'none' }}
          />
          <button
            onClick={sendMessage}
            disabled={loading || !input.trim()}
            style={{ background: '#4fa3e3', color: '#000', border: 'none', padding: '10px 20px',
              borderRadius: 8, fontWeight: 700, cursor: 'pointer', fontSize: 14,
              opacity: loading || !input.trim() ? 0.5 : 1 }}>
            {loading ? '...' : 'Enviar'}
          </button>
        </div>
      </div>
    </div>
  );
}
