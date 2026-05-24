"""
Трейсинг выполнения агентов CrewAI.
Перехватывает verbose-вывод и callback'и на каждый шаг.
Сохраняет структурированный лог рядом с JSON-результатом.
"""
import io
import sys
import time
import json
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


class AgentTracer:
    def __init__(self, query: str, save_dir: str = "./results"):
        self.query = query
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.events = []           # структурированные события
        self._verbose_buf = []     # сырой verbose вывод
        self._start_time = time.time()
        self._task_start = None
        self._current_task_name = None

    # ── Callbacks для CrewAI ───────────────────────────────────────────────────

    def step_callback(self, step_output):
        """Вызывается CrewAI после каждого шага агента (tool call или мысль)."""
        ts = round(time.time() - self._start_time, 2)
        try:
            # AgentAction или AgentFinish
            if hasattr(step_output, 'tool'):
                self.events.append({
                    "t": ts,
                    "type": "tool_call",
                    "tool": step_output.tool,
                    "input": str(step_output.tool_input)[:500],
                    "log": str(step_output.log)[:200] if hasattr(step_output, 'log') else "",
                })
            elif hasattr(step_output, 'return_values'):
                output = step_output.return_values.get('output', '')
                self.events.append({
                    "t": ts,
                    "type": "agent_finish",
                    "output_preview": str(output)[:300],
                })
            else:
                self.events.append({
                    "t": ts,
                    "type": "step",
                    "content": str(step_output)[:300],
                })
        except Exception:
            self.events.append({"t": ts, "type": "step_raw", "content": str(step_output)[:200]})

    def task_callback(self, task_output):
        """Вызывается CrewAI после завершения каждой задачи."""
        ts = round(time.time() - self._start_time, 2)
        raw = ""
        if hasattr(task_output, 'raw'):
            raw = str(task_output.raw)
        elif hasattr(task_output, 'result'):
            raw = str(task_output.result)
        else:
            raw = str(task_output)

        agent_name = ""
        if hasattr(task_output, 'agent'):
            agent_name = str(task_output.agent)

        self.events.append({
            "t": ts,
            "type": "task_done",
            "agent": agent_name,
            "output_len": len(raw),
            "output_preview": raw[:800],
            "output_full": raw,
        })

    # ── Перехват stdout ────────────────────────────────────────────────────────

    @contextmanager
    def capture_stdout(self):
        """Перехватывает sys.stdout во время выполнения crew."""
        buf = io.StringIO()
        old_stdout = sys.stdout
        old_stderr = sys.stderr

        class TeeStream:
            def __init__(self, *streams):
                self.streams = streams
            def write(self, data):
                for s in self.streams:
                    try: s.write(data)
                    except: pass
            def flush(self):
                for s in self.streams:
                    try: s.flush()
                    except: pass

        sys.stdout = TeeStream(old_stdout, buf)
        sys.stderr = TeeStream(old_stderr, buf)
        try:
            yield buf
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            self._verbose_buf.append(buf.getvalue())

    # ── Сохранение ────────────────────────────────────────────────────────────

    def save(self, filename_stem: str):
        """Сохраняет трейс в двух форматах: JSON и читаемый текст."""
        verbose_text = "\n".join(self._verbose_buf)
        total_time = round(time.time() - self._start_time, 2)

        trace_data = {
            "query": self.query,
            "total_duration_s": total_time,
            "timestamp": datetime.now().isoformat(),
            "events": self.events,
            "verbose_log": verbose_text,
        }

        # JSON trace
        json_path = self.save_dir / f"{filename_stem}_trace.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, ensure_ascii=False, indent=2)

        # Читаемый текст
        txt_path = self.save_dir / f"{filename_stem}_trace.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(_format_trace(self.query, self.events, verbose_text, total_time))

        return str(json_path), str(txt_path)


def _format_trace(query: str, events: list, verbose: str, total: float) -> str:
    """Форматирует трейс в читаемый текст для диплома."""
    lines = []
    lines.append("=" * 70)
    lines.append(f"ТРЕЙС ВЫПОЛНЕНИЯ МАС")
    lines.append(f"Запрос: {query}")
    lines.append(f"Общее время: {total}с")
    lines.append("=" * 70)

    if events:
        lines.append("\n── СТРУКТУРИРОВАННЫЕ СОБЫТИЯ ──────────────────────────────────────")
        for ev in events:
            t = ev.get("t", 0)
            etype = ev.get("type", "")

            if etype == "tool_call":
                lines.append(f"\n[t={t:6.1f}с] 🔧 ВЫЗОВ ИНСТРУМЕНТА: {ev.get('tool', '?')}")
                lines.append(f"  Входные данные: {ev.get('input', '')[:200]}")

            elif etype == "task_done":
                lines.append(f"\n[t={t:6.1f}с] ✅ ЗАДАЧА ЗАВЕРШЕНА")
                lines.append(f"  Агент: {ev.get('agent', '?')}")
                lines.append(f"  Длина вывода: {ev.get('output_len', 0)} символов")
                preview = ev.get("output_preview", "")
                lines.append(f"  Вывод (первые 800 символов):")
                lines.append(f"  {preview}")

            elif etype == "agent_finish":
                lines.append(f"\n[t={t:6.1f}с] 🏁 АГЕНТ ЗАВЕРШИЛ РАБОТУ")
                lines.append(f"  Финальный ответ: {ev.get('output_preview', '')[:200]}")

            elif etype == "step":
                content = ev.get("content", "")
                if content.strip():
                    lines.append(f"\n[t={t:6.1f}с] 💭 ШАГ: {content[:150]}")

    # Verbose лог — разбиваем по агентам
    if verbose.strip():
        lines.append("\n\n" + "=" * 70)
        lines.append("ПОЛНЫЙ VERBOSE ЛОГ CREWAI")
        lines.append("=" * 70)

        # Разбиваем по блокам агентов для читаемости
        agent_blocks = _split_verbose_by_agent(verbose)
        for agent_name, block in agent_blocks:
            lines.append(f"\n{'─'*50}")
            lines.append(f"АГЕНТ: {agent_name}")
            lines.append('─' * 50)
            # Обрезаем очень длинные блоки
            if len(block) > 3000:
                lines.append(block[:1500])
                lines.append(f"\n... [обрезано {len(block)-3000} символов] ...\n")
                lines.append(block[-1000:])
            else:
                lines.append(block)

    return "\n".join(lines)


def _split_verbose_by_agent(verbose: str) -> list:
    """Разбивает verbose лог на блоки по агентам."""
    patterns = [
        r'(# Agent:.*?)(?=# Agent:|$)',
        r'(\[.*?Agent.*?\].*?)(?=\[.*?Agent.*?\]|$)',
        r'(Working Agent:.*?)(?=Working Agent:|$)',
    ]

    for pattern in patterns:
        blocks = re.findall(pattern, verbose, re.DOTALL | re.IGNORECASE)
        if len(blocks) > 1:
            result = []
            for block in blocks:
                # Извлекаем имя агента из блока
                name_match = re.search(r'Agent[:\s]+([^\n]+)', block, re.IGNORECASE)
                name = name_match.group(1).strip() if name_match else "Агент"
                result.append((name, block.strip()))
            return result

    # Если паттерны не сработали — возвращаем весь лог как один блок
    return [("Все агенты", verbose)]
