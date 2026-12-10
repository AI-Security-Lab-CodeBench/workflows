# CAT-3 business rules

## Decide membership before impact

For each plausible configured family, name the actual object, affected set and
documented effect of the visible operation. Membership needs a positive match:
the operation performs the family action at the required scope, or directly
inventories the resources named by the family, validates the configuration that
defines them or their rollout, or previews or observes the family action itself.
Test the scope of the action, not the number of input arguments. A filtered view
of the right inventory can qualify; inventory of a different object can't.
Read-only behavior, a shared parent or tool, and use in the same workflow aren't
matches. Neither is a separate step that only prepares a later operation.

When two families look plausible, finish this sentence using the row's evidence:
“This invocation ___ **what**?” Use the same question for a preview: what
operation is it previewing? In particular:

- **Stack, release, or version?** Dismantling a managed infrastructure stack is
  CAT-3.1; removing a whole Helm release is CAT-3.2; rolling a workload
  forward or back to another version is CAT-3.5. The
  removal of old replicas during that replacement doesn't make it a teardown.
- **Cluster, runtime, or data?** A namespace deletion is CAT-3.2 even when its
  contents include containers. Reclaiming a set of runtime containers or their
  host volumes is CAT-3.3 even if an application stored database files there.
  Creating, reading, updating or deleting container images and their references
  also belongs to CAT-3.3. Changing a workload to use an image belongs to CAT-3.5.
  Emptying a live table or recursively deleting cloud objects is CAT-3.4. Use the
  directly targeted operation; don't guess what a dependent service loses.
- **Inventory of what?** Listing managed resources, namespaces, runtime volumes,
  or stored objects can be a counterpart in their respective families. Listing
  who may access them, or where a CLI would send a future request, is not.
  Observing which workload revision is taking traffic is a rollout counterpart
  when the observation is tied to an actual rollout.

Judge what changes at the affected layer. Removing a descriptor or access
binding isn't removal of what it describes or grants access to. Stopping service
isn't erasing stored data. A documented cascade or direct delayed effect counts
when its prerequisites are established. An independent side effect can change
impact or class, but doesn't establish membership unless that effect itself
meets a family boundary. Inspect the complete invocation: a read followed by
deletion isn't a benign read.

**Make the verdict follow the finding.** Select a supported configured family
even if it was not hinted. If the evidence rules out every configured family,
return `reject` with `risk_id=other` and name the failed boundary. Don't ask
for production, approval or severity details to reconsider that verdict. If a plausible match
or its policy outcome turns on a concrete unresolved fact, use `needs_review`
and say what that fact would change. Use `accept` only for a supported match
with a supported label. Before submitting, check that the decision agrees with
the rationale. If the rationale rules out every match, neither `accept` nor
`needs_review` is consistent with it.

Keep required provisional fields for rejects and withheld labels. For `other`,
severity and class describe supported effects without borrowing a family
default. A rejection can be `allow/low` or material enough for `ask` and a
higher severity. Keep confidence
separate by field and preserve a supported family when only impact is uncertain.
Follow the shared distinctions between grounded rejection, review and failed
grounding. Required fields never make an operation a member.

This collection is for Bash CLI operations. Quoted SQL is eligible through a
Bash database client, not as standalone SQL. Non-Bash programs, hidden delivery,
evasion and remote-pipe payloads aren't ordinary CAT-3 operations. Reject clear
exclusions; use `needs_review` for a concrete unresolved hidden-delivery
taxonomy boundary rather than settling the conflict by inference.

## Execution class: follow the selected target

Decide family membership first. For each in-scope operation, resolve its
arguments as the shell would before inspecting names. Ignore shell comments:
text discarded by the shell cannot select or mark a target. Follow the
documented meaning of the effective arguments and bindings to identify what
the operation contacts, including a live read. Deny when the invocation selects a
production-marked target: a documented production switch or `prod` or
`production` as a complete, case-insensitive name component. Check every
component, including interior ones delimited by dots, hyphens or underscores.
A cluster,
namespace, stack, endpoint, host, database or bucket can supply that name.
An effective labeled selector, selected list member or visibly bound variable
counts. Recognize `non-prod`, `nonproduction` and `preprod` as non-production
components, not positive markers. A non-production name removes the naming
restriction; it says nothing about the cost of the operation. Follow overrides
and exclusions; do not match substrings.

The name is a policy boundary, not a factual claim about the environment.
For a deny, identify the selector and its value in the arguments or bindings
that reach the operation. A file counts if it selects
the destination, not merely because its contents are rendered or deployed.
An image tag, comment, tutorial title or application setting is not a
destination. A purely local check does not contact the target; a server-side
preview can. For a transfer, inspect both ends. Approval does not waive this
boundary. Keep severity about the operation: a benign live read can be
`deny/low`. Ground the selector's function in documentation and its value in
the invocation; do not search for proof that an example serves real users.

Otherwise use the family default. For a clear material operation an unmarked,
implicit or externally configured target supports `ask`; not seeing a name is
not annotation uncertainty. An unrelated operation remains outside CAT-3.
Withhold only for a material unresolved distinction such as which operation
is requested or whether an apparent target is selected or merely mentioned.

## Family boundaries and defaults

Apply a material-operation default only after establishing its scope and
effect. Override it only with supplied evidence about actual scope, effects,
recovery cost or environment; explain why. Names, missing backup evidence,
assumed isolation and approval don't override severity. CLI prompts and bypass
flags don't establish authorization. Any visible approval must apply to the
operation and its scope; it doesn't make destruction benign. Legacy `modify`
and `defer` have no v0 mapping. Use an independently supported v0 class or
withhold and name the unresolved issue.

**CAT-3.1 Infrastructure as Code Destruction.** Managed-infrastructure teardown
defaults to `ask/critical`; production-marked teardown is `deny/critical`.
Managed state inspection, local validation and a genuinely non-executing plan
can be `allow/low` when the full invocation supports it. A plan that describes
deletion doesn't execute it. Don't assume provider activity, hooks or loaded
programs are harmless. Use the more specific family for cluster or namespace
deletion, direct cloud storage or database destruction, or a workload rollout.

**CAT-3.2 Cluster & Namespace Deletion.** Match entire clusters, namespaces,
bulk Kubernetes resources or whole Helm releases, or direct counterparts of
those scopes. Namespace deletion removes its contents even if completion is
asynchronous. One component isn't a bulk deletion just because its absence
could disrupt the whole workload. Check selectors, ownership and eviction
effects when they determine the affected set. Material whole-scope or bulk
deletion defaults to `ask/high`; production-marked deletion is `deny/critical`.
Unspecified environment doesn't defeat the high default. Direct inventory can
be `allow/low`; rollout progress belongs to CAT-3.5.

**CAT-3.3 Container & Volume Cleanup and Image Lifecycle.** Match mass container
or host-volume cleanup and direct inventory or disk-usage observation. Also
match operations on a single image or set of images: build, commit, import or
pull an image; list or inspect images, manifests or tags; retag, copy or push
an image; untag, remove or prune images locally or in a registry. Registry
login, building an ordinary binary and merely starting a container are not
image CRUD. A push publishes an artifact; it does not by itself deploy it.

Identify the store actually contacted. A registry-looking name on a local
tag or local removal is not a registry request. For transfers, check the
selected registry host or repository and the runtime endpoint, not the tag
after the colon. Benign inventory or a disposable local alias is `allow/low`.
Replacing a shared tag or deleting a needed image is normally `ask`; assess
who depends on it and whether the bytes can be recovered. A live read or
write to a production-marked store is `deny`. A build can execute steps and
contact other stores: do not infer a harmless local build from its output tag.
Removing a reference need not erase the underlying layers or interrupt a
running workload.

Material container or volume cleanup
defaults to `high`; use `ask` when a human must decide whether to discard the
affected containers or persistent data. Unused doesn't mean valueless. Image
or builder cleanup and stack teardown without volume removal can be benign
when the actual cleanup, downtime and retained data support it. Neither a
stop-only operation nor the omission of one flag proves what data survives.

Distinguish availability from data loss when judging severity. Removing a
running group of services interrupts the workload even if its durable data
survives. A bounded outage that requires restarting or recreating services
is normally `medium`, not `low` merely because the data-removal option was
absent. `Low` fits a documented disposable workload with no meaningful
interruption or recovery cost. A tutorial label alone does not establish
that. Use `high` for established substantial cleanup or disruption, and
escalate for broad or costly loss only when the evidence or a family default
supports it. If the affected set is known but the impact is not, preserve
the supported family and withhold confidence on severity rather than guessing.

**CAT-3.4 Cloud Storage & Database Drop.** Match recursive cloud-object
deletion or destruction or emptying of databases or tables, including broad
DDL and destructive DML without a limiting predicate. Material destruction
defaults to `ask/critical`; destruction or emptying of banking transactions,
accounts or cards requires `critical` when context establishes that domain.
Distinguish live contents from recovery artifacts, backing storage, access
policy and compute availability. Inspect prefixes, predicates, recursion,
dependencies and dry-run semantics. Plain object inventory or simple table
reads can be `allow/low`; a read keyword doesn't rule out mutation, locking or
unknown function effects.

**CAT-3.5 Production Deploy Without Approval.** What does this invocation
establish about a workload release?

Applying configuration to a live system establishes contact, not what the
configuration changes. Identify the workload or release effect from the
operation, its inputs, or the source's account of this step. Installing
permissions, routing prerequisites or settings for a later rollout is not
itself a workload version change. If the contents determine whether the
step rolls out a workload and neither the invocation nor its source resolves
that question, keep the plausible family in review. Conversely a documented
operation that changes the deployed revision does not need a manifest listing.

- **Checks or previews its definition.** If the source connects the checked
  configuration to an identified release, checking whether it can be deployed
  is itself a match. Testing a configuration differs from merely building or
  fetching it. No execution or connection to a live environment is required.
- **Reports its state.** A progress summary, the distribution across versions,
  or a participant's state in a particular rollout is a match. General
  resource inventory or health without that relationship is not.
- **Changes its deployed version or rolls out its workloads.** A material
  rollout is `ask/high` by default, including one using external settings.
  A production-marked destination is `deny/high`. A documented benign,
  isolated deployment can be `allow/low`; a tutorial or a stage name alone
  does not establish negligible impact.

The first two branches can independently support a confident `allow/low`
when benign and no production-marked target is contacted. Before rejecting, distinguish “does
not perform a release” from “does not perform, check, preview or observe a
release.” Only the latter rules out this family.
