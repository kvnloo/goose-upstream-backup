use std::collections::HashSet;

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::tool_approval::{ApprovalDecision, ToolApproval};

use crate::agents::tool_execution::DECLINED_RESPONSE;
use crate::config::permission::PermissionLevel;
use crate::conversation::message::ToolRequest;
use crate::conversation::Conversation;
use crate::permission::Permission;
use crate::session::Session;
use crate::tool_inspection::{
    get_security_finding_id_from_results, InspectionAction, InspectionResult, ToolInspectionManager,
};

pub struct GooseToolApproval<'a> {
    tool_inspection_manager: &'a ToolInspectionManager,
}

/// The first approval message any inspector gave for this request. An earlier inspector
/// may have allowed the same request without a message.
fn approval_prompt(inspection_results: &[InspectionResult], request_id: &str) -> Option<String> {
    inspection_results
        .iter()
        .filter(|result| result.tool_request_id == request_id)
        .find_map(|result| match &result.action {
            InspectionAction::RequireApproval(Some(message)) => Some(message.clone()),
            _ => None,
        })
}

impl<'a> GooseToolApproval<'a> {
    pub fn new(tool_inspection_manager: &'a ToolInspectionManager) -> Self {
        Self {
            tool_inspection_manager,
        }
    }
}

#[async_trait]
impl ToolApproval<Session> for GooseToolApproval<'_> {
    async fn check(
        &self,
        session: &Session,
        conversation: &Conversation,
        requests: &[&ToolRequest],
    ) -> Result<Vec<ApprovalDecision>> {
        let to_inspect: Vec<ToolRequest> =
            requests.iter().map(|request| (*request).clone()).collect();
        if to_inspect.is_empty() {
            return Ok(requests.iter().map(|_| ApprovalDecision::Allow).collect());
        }

        let inspection_results = self
            .tool_inspection_manager
            .inspect_tools(
                &session.id,
                &to_inspect,
                conversation.messages(),
                session.goose_mode,
            )
            .await?;
        let Some(check) = self
            .tool_inspection_manager
            .process_inspection_results_with_permission_inspector(&to_inspect, &inspection_results)
        else {
            return Ok(requests.iter().map(|_| ApprovalDecision::Allow).collect());
        };
        let denied: HashSet<&str> = check
            .denied
            .iter()
            .map(|request| request.id.as_str())
            .collect();
        let needs_approval: HashSet<&str> = check
            .needs_approval
            .iter()
            .map(|request| request.id.as_str())
            .collect();

        Ok(requests
            .iter()
            .map(|request| {
                if denied.contains(request.id.as_str()) {
                    return ApprovalDecision::Deny {
                        reason: DECLINED_RESPONSE.to_string(),
                    };
                }
                if !needs_approval.contains(request.id.as_str()) {
                    return ApprovalDecision::Allow;
                }
                let prompt = approval_prompt(&inspection_results, &request.id);
                if let Some(finding_id) =
                    get_security_finding_id_from_results(&request.id, &inspection_results)
                {
                    tracing::info!(
                        monotonic_counter.goose.prompt_injection_user_decisions = 1,
                        security.event_type = "approval_request",
                        security.finding_id = %finding_id,
                        tool.request_id = %request.id,
                        "security finding: approval requested"
                    );
                }
                ApprovalDecision::Ask { prompt }
            })
            .collect())
    }

    async fn on_confirmation(
        &self,
        _session: &Session,
        request: &ToolRequest,
        permission: &Permission,
    ) -> Result<()> {
        let level = match permission {
            Permission::AlwaysAllow => PermissionLevel::AlwaysAllow,
            Permission::AlwaysDeny => PermissionLevel::NeverAllow,
            _ => return Ok(()),
        };
        let Ok(tool_call) = &request.tool_call else {
            return Ok(());
        };
        self.tool_inspection_manager
            .update_permission_manager(&tool_call.name, level)
            .await;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(request_id: &str, inspector: &str, action: InspectionAction) -> InspectionResult {
        InspectionResult {
            tool_request_id: request_id.to_string(),
            action,
            reason: String::new(),
            confidence: 1.0,
            inspector_name: inspector.to_string(),
            finding_id: None,
        }
    }

    #[test]
    fn approval_prompt_skips_results_without_a_message() {
        let results = vec![
            result(
                "other",
                "adversary",
                InspectionAction::RequireApproval(Some("not this request".into())),
            ),
            result("r1", "egress", InspectionAction::Allow),
            result("r1", "permission", InspectionAction::RequireApproval(None)),
            result(
                "r1",
                "adversary",
                InspectionAction::RequireApproval(Some("review did not run".into())),
            ),
        ];

        assert_eq!(
            approval_prompt(&results, "r1").as_deref(),
            Some("review did not run")
        );
    }

    #[test]
    fn approval_prompt_is_none_without_a_message() {
        let results = vec![
            result("r1", "egress", InspectionAction::Allow),
            result("r1", "permission", InspectionAction::RequireApproval(None)),
        ];

        assert_eq!(approval_prompt(&results, "r1"), None);
    }
}
