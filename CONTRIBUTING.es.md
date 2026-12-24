# Contribuir a Swarms

<div align="left">
  <a href="https://swarms.world">
    <img src="https://github.com/kyegomez/swarms/blob/master/images/new_logo.png" style="margin: 15px; max-width: 500px" width="50%" alt="Logotipo de Swarms">
  </a>
</div>

<p align="left">
  <em>El framework de orquestación multiagente de nivel empresarial, listo para producción</em>
</p>

Swarms facilita la orquestación de agentes para automatizar trabajo del mundo real. Las contribuciones de cualquier tamaño son bienvenidas: la vía de entrada más rápida es un `good first issue`.

| Dónde ayudar | En qué consiste |
|---|---|
| Pruebas | Cubrir el código existente en `swarms/`, añadir casos límite y pruebas de integración |
| Documentación | Corregir docstrings, añadir ejemplos en `examples/`, ampliar `docs/` |
| Arquitecturas de enjambre | Nuevos métodos de orquestación multiagente en `swarms/structs/` |
| Agentes | Agentes especializados nuevos o mejorados (finanzas, medicina, código, investigación) |
| Limpieza | Eliminar código muerto, quitar implementaciones duplicadas, simplificar funciones |
| Rendimiento | Ejecución de enjambres más rápida y económica |

- [Good First Issues](https://github.com/kyegomez/swarms/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22) · [Tablero de contribuciones](https://github.com/users/kyegomez/projects/1)

---

## Configuración

```bash
git clone https://github.com/kyegomez/swarms.git
cd swarms
pip install -e .          # o bien: uv pip install -e .
```

Crea un archivo `.env` en la raíz del proyecto:

```bash
OPENAI_API_KEY="tu-clave"
ANTHROPIC_API_KEY="tu-clave"
GROQ_API_KEY="tu-clave"
WORKSPACE_DIR="agent_workspace"
```

[Documentación de configuración del entorno →](https://docs.swarms.world/environment-setup)

**Estructura**: `swarms/agents/` (agentes) · `swarms/structs/` (enjambres + flujos de trabajo) · `swarms/tools/` · `swarms/prompts/` · `swarms/utils/` · `examples/` · `tests/` (refleja la estructura de `swarms/`) · `docs/`

---

## Reportar problemas

Busca primero entre los issues existentes. Si es nuevo, abre un [informe de error](https://github.com/kyegomez/swarms/issues/new?template=bug_report.md) o una [solicitud de funcionalidad](https://github.com/kyegomez/swarms/issues/new?template=feature_request.md) con un título conciso, los pasos para reproducirlo, el comportamiento esperado frente al real y los registros. Etiquétalo adecuadamente.

---

## Mensajes Git WARP

Todo mensaje de commit, título de PR y título de issue en este repositorio debe usar la notación abreviada WARP (Warp Speed Protocol). Esto se aplica por igual a personas y a agentes de IA.

```
[TYPE][Function/FileName][Short Description]
```

- `TYPE`: el tipo de cambio, en mayúsculas; por ejemplo, `FEAT`, `FIX`, `DOCS`, `REFACTOR`, `TEST`, `CHORE`.
- `Function/FileName`: la función, clase, módulo o archivo al que se refiere el cambio.
- `Short Description`: una línea, en imperativo, que diga qué cambió.

```
[FIX][Agent._run][Raise AgentLLMError after retry exhaustion]
[FEAT][MCPDeployer][Serve several agents as separate tools]
[DOCS][README][Add the MCPDeployer section]
```

La especificación completa, con la lista de tipos, las reglas de validación y ejemplos, es la [WARP Git Message Skill](https://swarms.world/prompt/32d1e7b4-34da-4035-bc05-d18f8e71a2f1) en el marketplace de Swarms. Los agentes pueden cargarla directamente; las personas pueden leerla.

Los issues y PR que no siguen WARP se clasifican después de los que sí lo hacen, así que cabe esperar un retraso en la revisión y la fusión si no se usa.

---

## Pull requests

```bash
git checkout -b fix/short-description
# haz el cambio, añade una prueba
pytest tests/
git commit -am "[FIX][Y][Fix X]"
git push origin fix/short-description
```

Después abre el PR contra `master` con un título WARP, describe el problema que resuelve y enlaza el issue (`Fixes #1234`).

### Mantén los PR cortos y simples

La capacidad de revisión es el cuello de botella. El tamaño del PR es el factor que más influye en la rapidez con la que se fusiona tu trabajo: un PR pequeño y evidente se fusiona en horas; uno grande puede quedarse semanas.

**Alcance**

- Un PR, un cambio: una corrección de error, una funcionalidad o una refactorización. ¿Encuentras un segundo problema? Abre un segundo PR.
- Cuantos menos archivos, mejor. **Los PR con varios archivos tardan bastante más en revisarse**: quien revisa tiene que abarcar todo el cambio a la vez.
- Divide el trabajo grande en una secuencia de PR pequeños que se sostengan por sí solos y dejen el código funcionando en cada paso.
- Nada de cambios de pasada: no mezcles reformateos, renombrados, actualizaciones de dependencias ni limpiezas ajenas en un PR funcional.
- No reformatees los archivos que estás editando. Cambia solo las líneas necesarias; el ruido de espacios en blanco oculta la corrección real.

**Tamaño**

| Diff | Expectativa |
|---|---|
| < ~100 líneas | Ideal: se revisa rápido |
| 100–300 líneas | Bien si es un cambio coherente |
| > ~300 líneas | Revisión lenta, o petición de dividirlo |
| Muchos archivos sin relación | Probablemente se pedirá dividirlo antes de revisarlo |

**Código**

- El cambio más pequeño que resuelva el problema. No reescribas código que simplemente esté cerca.
- Reutiliza lo que ya existe en lugar de añadir una implementación paralela.
- Nada de abstracción especulativa: sin opciones ni ganchos para casos que nadie ha pedido.
- Sin dependencias nuevas salvo que sean inevitables; justifícalas en la descripción.
- Elimina el código muerto en lugar de marcarlo como obsoleto, y hazlo en su propio PR.

**Antes de abrirlo**

- [ ] El diff contiene solo cambios relacionados con el propósito declarado
- [ ] Sin bloques grandes de comentarios ni código comentado
- [ ] Prueba añadida; `pytest tests/` pasa
- [ ] `black` / `flake8` sin errores, sin reformateos ajenos
- [ ] La descripción explica el problema y enlaza el issue

Un PR pequeño y enfocado se fusiona más rápido que uno grande, incluso cuando el grande es mejor trabajo.

---

## Estándares de código

- **Anotaciones de tipos** en cada función y método.
- **Docstrings** en cada clase, función y método públicos (estilo [Google](http://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) o [NumPy](https://numpydoc.readthedocs.io/en/latest/format.html)): descripción, `Args`, `Returns`, `Raises`.
- **Pruebas** para cada funcionalidad y corrección de error, en `tests/` reflejando la estructura de `swarms/`. Se ejecutan con `pytest tests/`.
- **Estilo**: PEP 8, aplicado con `black` y `flake8`. Sigue el código circundante.
- **Documentación**: actualiza `docs/` cuando cambies la API pública.

### Comentarios

Escribe código que se explique por sí mismo; comenta solo lo que no pueda explicar.

- **Sin bloques de comentarios de varias líneas**: nada de pancartas, divisores de sección, arte ASCII ni explicaciones de varios párrafos. La explicación va en el docstring.
- Una línea corta para una decisión no evidente es el tamaño adecuado.
- Nada de código comentado: el historial de git lo conserva.
- No repitas el código (`# loop over agents` encima de un bucle `for`).

```python
# Mal: un bloque que repite el código y queda obsoleto
# ------------------------------------------------------------
# This function takes a list of agents and runs each of them
# against the provided task, collecting the results into a
# list which is then returned to the caller.
# ------------------------------------------------------------
def run_all(agents: List[Agent], task: str) -> List[str]:
    return [agent.run(task) for agent in agents]

# Bien: docstring para el contrato, un comentario solo para la sorpresa
def run_all(agents: List[Agent], task: str) -> List[str]:
    """Run ``task`` on each agent and return their outputs in order."""
    # Sequential on purpose: agents share a rate-limited client.
    return [agent.run(task) for agent in agents]
```

---

## Recursos

| | |
|---|---|
| Documentación | [docs.swarms.world](https://docs.swarms.world) · [Inicio rápido](https://docs.swarms.world/quickstart) · [API de agentes](https://docs.swarms.world/api/agent) |
| Ejemplos | [examples/](https://github.com/kyegomez/swarms/tree/master/examples) — [single_agent](https://github.com/kyegomez/swarms/tree/master/examples/single_agent), [multi_agent](https://github.com/kyegomez/swarms/tree/master/examples/multi_agent), [tools](https://github.com/kyegomez/swarms/tree/master/examples/tools) |
| Arquitecturas | [SequentialWorkflow](https://docs.swarms.world/api/sequential-workflow) · [AgentRearrange](https://docs.swarms.world/api/agent-rearrange) · [MixtureOfAgents](https://docs.swarms.world/api/mixture-of-agents) · [GraphWorkflow](https://docs.swarms.world/api/graph-workflow) · [GroupChat](https://docs.swarms.world/api/group-chat) · [SwarmRouter](https://docs.swarms.world/api/swarm-router) |
| Comunidad | [Discord](https://discord.gg/EamjgSaEQf) · [Twitter](https://twitter.com/kyegomez) · [LinkedIn](https://www.linkedin.com/company/the-swarm-corporation) · [YouTube](https://www.youtube.com/channel/UC9yXyitkbU_WSy7bd_41SqQ) · [Eventos](https://lu.ma/swarms_calendar) · [Blog](https://medium.com/@kyeg) |
| Incorporación | [Reserva una sesión con el mantenedor](https://cal.com/swarms/swarms-onboarding-session) |

Sé respetuoso, da y recibe comentarios abiertamente y colabora. Consulta [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

---

Las contribuciones se licencian bajo la [licencia Apache](LICENSE). Si usas Swarms en investigación, cítalo mediante [CITATION.cff](./CITATION.cff).

**¡Feliz contribución! 🚀**
