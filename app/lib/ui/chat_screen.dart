import 'package:flutter/scheduler.dart';
import 'package:material_ui/material_ui.dart';

import '../app/chat_controller.dart';
import '../app/strings.dart';
import '../rag/bundle.dart';
import 'app_scope.dart';
import 'settings_screen.dart';

/// Chat: streaming tokens, stop, sources, not-found and error states.
/// Model and retrieved text are shown as plain [Text], never as markup.
///
/// Greeklish: the query hook transliterates for matching only (Dart port of the
/// Python engine, vocabulary from the index). The user's text is always shown
/// as typed; the "Searched as" caption shows the (transliterated, normalised)
/// copy that matching actually used first.
class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final _input = TextEditingController();
  final _scroll = ScrollController();

  @override
  void dispose() {
    _input.dispose();
    _scroll.dispose();
    super.dispose();
  }

  void _send(ChatController chat) {
    final t = _input.text;
    if (t.trim().isEmpty || chat.busy) return;
    _input.clear();
    chat.ask(t);
  }

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    final chat = app.chat!;
    return ListenableBuilder(
      listenable: Listenable.merge([app, chat]),
      builder: (context, _) {
        final s = app.s;
        // Follow new text only while the reader is at the bottom.
        final atBottom = !_scroll.hasClients || _scroll.position.maxScrollExtent - _scroll.position.pixels < 80;
        if (atBottom) {
          SchedulerBinding.instance.addPostFrameCallback((_) {
            if (_scroll.hasClients) _scroll.jumpTo(_scroll.position.maxScrollExtent);
          });
        }
        return Scaffold(
          appBar: AppBar(
            title: Text(s.t('chat.title')),
            actions: [
              IconButton(
                key: const Key('open-settings'),
                tooltip: s.t('nav.settings'),
                icon: const Icon(Icons.settings),
                onPressed: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const SettingsScreen())),
              ),
            ],
          ),
          body: SafeArea(
            child: Column(
              children: [
                Expanded(
                  child: chat.messages.isEmpty
                      ? Center(
                          child: Padding(
                            padding: const EdgeInsets.all(24),
                            child: Text(s.t('chat.empty'), key: const Key('chat-empty'), textAlign: TextAlign.center),
                          ),
                        )
                      : ListView.builder(
                          key: const Key('chat-list'),
                          controller: _scroll,
                          padding: const EdgeInsets.all(12),
                          itemCount: chat.messages.length,
                          itemBuilder: (_, i) => _MessageView(message: chat.messages[i], s: s, chat: chat),
                        ),
                ),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 12),
                  child: Text(s.t('chat.disclaimer'),
                      key: const Key('chat-disclaimer'), style: Theme.of(context).textTheme.bodySmall),
                ),
                _Composer(
                  controller: _input,
                  s: s,
                  busy: chat.busy,
                  // The single runtime is unloaded during a speed probe or a model change: nothing can be asked.
                  enabled: !app.heavyBusy,
                  onSend: () => _send(chat),
                  onStop: chat.stop,
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _Composer extends StatelessWidget {
  const _Composer({
    required this.controller,
    required this.s,
    required this.busy,
    required this.enabled,
    required this.onSend,
    required this.onStop,
  });
  final TextEditingController controller;
  final Strings s;
  final bool busy;
  final bool enabled;
  final VoidCallback onSend;
  final VoidCallback onStop;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.all(8),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            Expanded(
              child: TextField(
                key: const Key('chat-input'),
                controller: controller,
                enabled: enabled,
                minLines: 1,
                maxLines: 5,
                textInputAction: TextInputAction.newline,
                keyboardType: TextInputType.multiline,
                decoration: InputDecoration(hintText: s.t('chat.hint'), border: const OutlineInputBorder()),
              ),
            ),
            const SizedBox(width: 8),
            if (busy)
              IconButton.filled(
                key: const Key('chat-stop'),
                tooltip: s.t('chat.stop'),
                icon: const Icon(Icons.stop),
                onPressed: onStop,
              )
            else
              IconButton.filled(
                key: const Key('chat-send'),
                tooltip: s.t('chat.send'),
                icon: const Icon(Icons.send),
                onPressed: enabled ? onSend : null,
              ),
          ],
        ),
      );
}

class _MessageView extends StatelessWidget {
  const _MessageView({required this.message, required this.s, required this.chat});
  final ChatMessage message;
  final Strings s;
  final ChatController chat;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    if (message.role == MessageRole.user) {
      return Align(
        alignment: Alignment.centerRight,
        child: Semantics(
          label: '${s.t('chat.you')}: ${message.text}',
          child: ExcludeSemantics(
            child: Container(
              margin: const EdgeInsets.symmetric(vertical: 4),
              padding: const EdgeInsets.all(12),
              constraints: BoxConstraints(maxWidth: MediaQuery.sizeOf(context).width * 0.85),
              decoration: BoxDecoration(color: cs.primaryContainer, borderRadius: BorderRadius.circular(12)),
              // Original text exactly as typed (Greek, English or Greeklish).
              child: Text(message.text, style: TextStyle(color: cs.onPrimaryContainer)),
            ),
          ),
        ),
      );
    }
    return _AssistantView(message: message, s: s, chat: chat);
  }
}

class _AssistantView extends StatelessWidget {
  const _AssistantView({required this.message, required this.s, required this.chat});
  final ChatMessage message;
  final Strings s;
  final ChatController chat;

  static const _flagKeys = {
    'nonGreek': 'chat.flag.nonGreek',
    'repetition': 'chat.flag.repetition',
    'dump': 'chat.flag.dump',
    'noOverlap': 'chat.flag.noOverlap',
  };

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final tt = Theme.of(context).textTheme;
    final m = message;
    final children = <Widget>[];

    if (m.searchedAs != null) {
      children.add(Text(s.t('chat.searchedAs', {'q': m.searchedAs!}), key: const Key('searched-as'), style: tt.bodySmall));
    }
    switch (m.status) {
      case AnswerStatus.retrieving:
        children.add(_Status(icon: Icons.search, text: s.t('chat.retrieving'), busy: true));
      case AnswerStatus.notFound:
        children.add(_Notice(
          key: const Key('not-found'),
          icon: Icons.search_off,
          text: s.t('chat.notFound'),
          color: cs.secondaryContainer,
          onColor: cs.onSecondaryContainer,
        ));
        final g = m.gate;
        if (g != null) {
          // The gate is provisional (invented corpus): say so next to the refusal, with the score and threshold.
          children.add(Padding(
            padding: const EdgeInsets.only(top: 4),
            child: Text(
              s.t('chat.gate', {
                'name': '${g['score_name']}',
                'score': g['score'] is num ? (g['score'] as num).toStringAsFixed(3) : '-',
                'threshold': (g['threshold'] as num).toStringAsFixed(3),
                'status': s.t(g['fallback'] != null ? 'gate.fallback.${g['fallback']}' : 'gate.status.${g['status']}'),
              }),
              key: const Key('gate-info'),
              style: tt.bodySmall,
            ),
          ));
        }
      case AnswerStatus.error:
        children
          ..add(_Notice(
            key: const Key('answer-error'),
            icon: Icons.error_outline,
            text: s.t('chat.error', {'why': s.t('chat.error.${m.errorReason ?? 'model'}')}),
            color: cs.errorContainer,
            onColor: cs.onErrorContainer,
          ))
          ..add(TextButton.icon(
            key: const Key('answer-retry'),
            onPressed: chat.busy ? null : chat.retry,
            icon: const Icon(Icons.refresh),
            label: Text(s.t('common.retry')),
          ));
      case AnswerStatus.streaming:
      case AnswerStatus.done:
      case AnswerStatus.stopped:
        children.add(Text(m.text, key: const Key('answer-text')));
        if (m.status == AnswerStatus.streaming) {
          children.add(_Status(icon: Icons.edit, text: s.t('chat.streaming'), busy: true));
        }
        if (m.status == AnswerStatus.stopped) {
          children.add(_Status(icon: Icons.stop_circle_outlined, text: s.t('chat.stopped')));
        }
        for (final f in m.flags) {
          children.add(_Notice(
            key: Key('flag-$f'),
            icon: Icons.warning_amber,
            text: s.t(_flagKeys[f] ?? f),
            color: cs.tertiaryContainer,
            onColor: cs.onTertiaryContainer,
          ));
        }
        if (m.hits.isNotEmpty && m.status != AnswerStatus.streaming) {
          children.add(_Sources(hits: m.hits, s: s));
        }
    }
    return Align(
      alignment: Alignment.centerLeft,
      child: Semantics(
        container: true,
        label: s.t('chat.assistant'),
        // Material (not a decorated Container): the sources ListTiles paint on it.
        child: Container(
          margin: const EdgeInsets.symmetric(vertical: 4),
          constraints: BoxConstraints(maxWidth: MediaQuery.sizeOf(context).width * 0.92),
          child: Material(
            color: cs.surfaceContainerHighest,
            borderRadius: BorderRadius.circular(12),
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: children),
            ),
          ),
        ),
      ),
    );
  }
}

class _Status extends StatelessWidget {
  const _Status({required this.icon, required this.text, this.busy = false});
  final IconData icon;
  final String text;
  final bool busy;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.only(top: 4),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          busy
              ? const SizedBox(width: 14, height: 14, child: CircularProgressIndicator(strokeWidth: 2))
              : Icon(icon, size: 16),
          const SizedBox(width: 6),
          Flexible(child: Text(text, style: Theme.of(context).textTheme.bodySmall)),
        ]),
      );
}

class _Notice extends StatelessWidget {
  const _Notice({super.key, required this.icon, required this.text, required this.color, required this.onColor});
  final IconData icon;
  final String text;
  final Color color;
  final Color onColor;

  @override
  Widget build(BuildContext context) => Container(
        margin: const EdgeInsets.only(top: 6),
        padding: const EdgeInsets.all(8),
        decoration: BoxDecoration(color: color, borderRadius: BorderRadius.circular(8)),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Icon(icon, size: 18, color: onColor),
          const SizedBox(width: 8),
          Expanded(child: Text(text, style: TextStyle(color: onColor))),
        ]),
      );
}

class _Sources extends StatelessWidget {
  const _Sources({required this.hits, required this.s});
  final List<Chunk> hits;
  final Strings s;

  @override
  Widget build(BuildContext context) => ExpansionTile(
        key: const Key('sources'),
        tilePadding: EdgeInsets.zero,
        initiallyExpanded: true,
        title: Text('${s.t('chat.sources')} (${hits.length})'),
        children: [
          for (final h in hits)
            ListTile(
              key: Key('source-${h.chunkId}'),
              dense: true,
              contentPadding: EdgeInsets.zero,
              leading: const Icon(Icons.menu_book_outlined),
              title: Text(h.chunkId),
              subtitle: Text('${s.t('chat.source.range', {'a': h.start, 'b': h.end})}\n${h.text}', maxLines: 4, overflow: TextOverflow.ellipsis),
            ),
        ],
      );
}
