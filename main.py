import sys
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.live import Live
from rich.table import Table
from chat_engine import ChatEngine
from datetime import datetime

def main():
    console = Console()
    
    try:
        engine = ChatEngine()
    except Exception as e:
        console.print(f"[bold red]Failed to initialize:[/bold red] {e}")
        return

    console.print(Panel.fit(
        "[bold blue]Personal Chat Assistant[/bold blue]\n[dim]Powered by Qwen2.5-3B[/dim]",
        border_style="blue"
    ))
    console.print("[dim]Commands: /exit, /clear, /undo, /export, /import, /stats, /research <topic>[/dim]\n")

    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/bold green]")
            
            if user_input.lower() in ['quit', 'exit', '/exit']:
                console.print("[yellow]Goodbye![/yellow]")
                break
            
            if user_input.lower() == '/clear':
                engine.long_term_memory.clear()
                console.print("[red]Memory cleared.[/red]")
                continue
            
            if user_input.lower() == '/undo':
                if engine.long_term_memory.undo_last_exchange():
                    console.print("[yellow]Last exchange removed.[/yellow]")
                else:
                    console.print("[red]Nothing to undo.[/red]")
                continue
            
            if user_input.lower().startswith('/export'):
                parts = user_input.split(maxsplit=1)
                filename = parts[1] if len(parts) > 1 else f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                try:
                    engine.long_term_memory.export_memory(filename)
                    console.print(f"[green]Exported to {filename}[/green]")
                except Exception as e:
                    console.print(f"[red]Export failed: {e}[/red]")
                continue
            
            if user_input.lower().startswith('/import'):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2:
                    console.print("[red]Usage: /import <filename>[/red]")
                    continue
                try:
                    engine.long_term_memory.import_memory(parts[1])
                    console.print(f"[green]Imported from {parts[1]}[/green]")
                except Exception as e:
                    console.print(f"[red]Import failed: {e}[/red]")
                continue
            
            if user_input.lower().startswith('/research'):
                topic = user_input.replace('/research', '', 1).strip()
                if not topic:
                    console.print("[red]Usage: /research <topic>[/red]")
                    continue
                
                console.print(f"[bold cyan]Starting Deep Research on: {topic}[/bold cyan]")
                console.print("[dim]Generating plan and executing searches... (this may take a minute)[/dim]")
                
                response_text = ""
                with Live(console=console, refresh_per_second=10) as live:
                    def status_update(msg):
                        live.update(Panel(f"[yellow]{msg}[/yellow]", title="Researching", border_style="yellow"))
                    
                    for chunk in engine.researcher.research_and_report(topic, callback=status_update):
                        response_text += chunk
                        live.update(Panel(Markdown(response_text), title="[bold blue]Research Report[/bold blue]", border_style="blue"))
                
                # Save to memory
                engine.long_term_memory.add_memory(f"/research {topic}", metadata={'role': 'user'})
                engine.long_term_memory.add_memory(response_text, metadata={'role': 'assistant'})
                
                console.print("")
                continue
            
            if user_input.lower() == '/stats':
                stats = engine.get_token_usage()
                table = Table(title="Usage Statistics")
                table.add_column("Metric", style="cyan")
                table.add_column("Value", style="green")
                table.add_row("Last Response Tokens", str(stats['last_response_tokens']))
                table.add_row("Context Window", str(stats['context_size']))
                table.add_row("Messages in Memory", str(stats['messages_in_memory']))
                console.print(table)
                continue

            if user_input.lower() == '/listen':
                try:
                    from voice_assistant import VoiceAssistant
                    console.print("[bold cyan]Initializing Voice Assistant...[/bold cyan]")
                    # Use 'alexa' or 'hey_jarvis' depending on what's available/default
                    va = VoiceAssistant() 
                    
                    def voice_callback(text):
                        console.print(f"[bold green]You said:[/bold green] {text}")
                        process_chat(engine, console, text)
                    
                    console.print("[bold yellow]Voice Mode Active. Say 'Hey Jarvis' (or 'Alexa') to speak.[/bold yellow]")
                    console.print("[dim]Press Ctrl+C to exit Voice Mode.[/dim]")
                    
                    try:
                        va.listen_loop(voice_callback)
                    except KeyboardInterrupt:
                        console.print("\n[bold red]Voice Mode Deactivated.[/bold red]")
                        
                except ImportError:
                    console.print("[bold red]Error:[/bold red] Voice dependencies not installed.")
                except Exception as e:
                    console.print(f"[bold red]Error:[/bold red] {e}")
                continue

            if not user_input.strip():
                continue

            process_chat(engine, console, user_input)

        except KeyboardInterrupt:
            console.print("\n[yellow]Goodbye![/yellow]")
            break
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {str(e)}")

def process_chat(engine, console, user_input):
    # Stream the response (ReAct or Normal)
    response_text = ""
    with Live(console=console, refresh_per_second=20) as live:
        for token in engine.chat_stream(user_input):
            response_text += token
            live.update(Panel(
                Markdown(response_text),
                title="[bold blue]Assistant[/bold blue]",
                border_style="blue",
                expand=False
            ))
    
    # Show token count if enabled
    if engine.config.getboolean('ui', 'show_token_usage'):
        stats = engine.get_token_usage()
        console.print(f"[dim]{stats['last_response_tokens']} tokens ({stats['tokens_per_second']} t/s) | {stats['messages_in_memory']} messages[/dim]")
    
    console.print("")  # Add spacing

if __name__ == "__main__":
    main()
