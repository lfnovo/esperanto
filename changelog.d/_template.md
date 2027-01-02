{#- Keep a Changelog style. Issue references live in the fragment text, so the
    issue list towncrier collects (`values`) is deliberately not rendered. -#}
{%- for section, _ in sections.items() -%}
{%- for category, val in definitions.items() if category in sections[section] -%}
{{- "\n### " ~ definitions[category]['name'] ~ "\n\n" -}}
{%- for text, values in sections[section][category].items() -%}
{{- "- " ~ text ~ "\n" -}}
{%- endfor -%}
{%- endfor -%}
{%- endfor -%}
{{- "\n" -}}
