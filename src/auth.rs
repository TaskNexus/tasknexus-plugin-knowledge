use std::collections::{HashMap, HashSet};

use axum::{
    Json,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use percent_encoding::percent_decode_str;
use serde_json::{Value, json};
use sqlx::{PgPool, Row};
use uuid::Uuid;

pub const PLUGIN_ID: &str = "knowledge";

#[derive(Debug, Clone)]
pub struct PluginError {
    pub status: StatusCode,
    pub message: String,
}

impl PluginError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: message.into(),
        }
    }

    pub fn forbidden(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
        }
    }

    pub fn bad_gateway(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

impl IntoResponse for PluginError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({
                "error": self.message,
                "detail": self.message
            })),
        )
            .into_response()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedCaller {
    pub id: i64,
    pub username: String,
    pub platform_role: String,
    pub is_superuser: bool,
    pub is_active: bool,
}

impl AuthenticatedCaller {
    pub fn is_platform_owner(&self) -> bool {
        self.is_superuser
            || matches!(
                self.platform_role.trim().to_ascii_uppercase().as_str(),
                "OWNER" | "SUPER_ADMIN" | "SUPERADMIN"
            )
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginActionRule {
    pub allowed_roles: Vec<String>,
    pub allowed_user_ids: HashSet<i64>,
}

impl PluginActionRule {
    pub fn is_configured(&self) -> bool {
        !self.allowed_roles.is_empty() || !self.allowed_user_ids.is_empty()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginAccessPolicy {
    pub allowed_roles: Vec<String>,
    pub allowed_user_ids: HashSet<i64>,
    pub action_permissions: HashMap<String, PluginActionRule>,
}

#[derive(Debug, Clone)]
pub struct DatasetAccessMeta {
    pub id: Uuid,
    pub project_id: i32,
    pub permission: String,
    pub is_shared: bool,
    pub created_by_id: i64,
}

pub fn decode_header_value(raw_value: &str) -> String {
    percent_decode_str(raw_value.trim())
        .decode_utf8_lossy()
        .into_owned()
}

pub fn constant_time_equals(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0u8;
    for (&left_byte, &right_byte) in left.iter().zip(right.iter()) {
        difference |= left_byte ^ right_byte;
    }
    difference == 0
}

pub fn verify_internal_token(headers: &HeaderMap, expected_token: &str) -> Result<(), PluginError> {
    let expected = expected_token.trim();
    if expected.is_empty() {
        return Err(PluginError::unauthorized(
            "未配置插件内部鉴权令牌，拒绝访问内部接口。",
        ));
    }
    let provided = headers
        .get("x-tasknexus-plugin-token")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    if provided.is_empty() || !constant_time_equals(provided.as_bytes(), expected.as_bytes()) {
        return Err(PluginError::unauthorized("插件内部鉴权令牌缺失或校验失败。"));
    }
    Ok(())
}

pub fn verify_proxy_token_if_configured(
    headers: &HeaderMap,
    expected_token: &str,
) -> Result<(), PluginError> {
    if expected_token.trim().is_empty() {
        return Ok(());
    }
    verify_internal_token(headers, expected_token)
}

pub fn extract_header_user_id(headers: &HeaderMap) -> Option<i64> {
    headers
        .get("x-tasknexus-user-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.trim().parse::<i64>().ok())
        .filter(|user_id| *user_id > 0)
}

pub fn extract_header_username(headers: &HeaderMap) -> String {
    headers
        .get("x-tasknexus-username")
        .and_then(|value| value.to_str().ok())
        .map(decode_header_value)
        .unwrap_or_default()
}

pub fn role_rank(role: &str) -> i32 {
    match role.trim().to_ascii_uppercase().as_str() {
        "REPORTER" => 0,
        "DEVELOPER" | "MEMBER" => 1,
        "MAINTAINER" | "ADMIN" => 2,
        "OWNER" | "SUPER_ADMIN" | "SUPERADMIN" => 3,
        _ => -1,
    }
}

pub fn default_required_role(action: &str) -> Option<&'static str> {
    match action {
        "knowledge.view" => Some("REPORTER"),
        "knowledge.manage" => Some("DEVELOPER"),
        "platform.plugin_manage" => Some("OWNER"),
        _ => None,
    }
}

pub fn parse_role_list(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(|role| role.trim().to_ascii_uppercase())
                .filter(|role| !role.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

pub fn parse_user_id_set(value: &Value) -> HashSet<i64> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|entry| {
                    entry.as_i64().or_else(|| {
                        entry
                            .as_str()
                            .and_then(|text| text.trim().parse::<i64>().ok())
                    })
                })
                .filter(|user_id| *user_id > 0)
                .collect()
        })
        .unwrap_or_default()
}

pub fn parse_access_policy(
    allowed_roles: &Value,
    allowed_user_ids: &Value,
    action_permissions: &Value,
) -> PluginAccessPolicy {
    let mut rules = HashMap::new();
    if let Some(entries) = action_permissions.as_object() {
        for (action_key, rule_value) in entries {
            if let Some(rule_object) = rule_value.as_object() {
                let rule = PluginActionRule {
                    allowed_roles: rule_object
                        .get("allowed_roles")
                        .map(parse_role_list)
                        .unwrap_or_default(),
                    allowed_user_ids: rule_object
                        .get("allowed_user_ids")
                        .map(parse_user_id_set)
                        .unwrap_or_default(),
                };
                if rule.is_configured() {
                    rules.insert(action_key.trim().to_string(), rule);
                }
            }
        }
    }
    PluginAccessPolicy {
        allowed_roles: parse_role_list(allowed_roles),
        allowed_user_ids: parse_user_id_set(allowed_user_ids),
        action_permissions: rules,
    }
}

pub fn evaluate_plugin_access(
    caller: &AuthenticatedCaller,
    policy: &PluginAccessPolicy,
) -> bool {
    if !caller.is_active {
        return false;
    }
    if caller.is_platform_owner() {
        return true;
    }
    let plugin_restricted =
        !policy.allowed_roles.is_empty() || !policy.allowed_user_ids.is_empty();
    if !plugin_restricted {
        return true;
    }
    if policy.allowed_user_ids.contains(&caller.id) {
        return true;
    }
    policy
        .allowed_roles
        .iter()
        .any(|role| role.eq_ignore_ascii_case(&caller.platform_role))
}

pub fn evaluate_action_permission(
    caller: &AuthenticatedCaller,
    effective_role: &str,
    action: &str,
    policy: &PluginAccessPolicy,
    platform_matrix_override: Option<&str>,
) -> Result<(), PluginError> {
    if !caller.is_active {
        return Err(PluginError::unauthorized("当前用户已被禁用。"));
    }
    if caller.is_platform_owner() {
        return Ok(());
    }
    if action.starts_with("knowledge.") {
        if !evaluate_plugin_access(caller, policy) {
            return Err(PluginError::forbidden("当前用户无权访问知识库插件。"));
        }
        if let Some(action_rule) = policy.action_permissions.get(action)
            && action_rule.is_configured()
        {
            let user_allowed = action_rule.allowed_user_ids.contains(&caller.id);
            let role_allowed = action_rule
                .allowed_roles
                .iter()
                .any(|role| role.eq_ignore_ascii_case(effective_role));
            if user_allowed || role_allowed {
                return Ok(());
            }
            return Err(PluginError::forbidden(format!("无权执行操作：{action}。")));
        }
    }

    let required_role = platform_matrix_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| default_required_role(action))
        .ok_or_else(|| PluginError::forbidden(format!("未知的操作权限：{action}。")))?;

    if role_rank(effective_role) >= role_rank(required_role) {
        return Ok(());
    }

    Err(PluginError::forbidden(format!(
        "权限不足，执行 {action} 需要至少 {required_role} 角色。"
    )))
}

pub async fn load_active_caller(
    pool: &PgPool,
    user_id: i64,
    header_username: &str,
) -> Result<AuthenticatedCaller, PluginError> {
    let row = sqlx::query(
        "SELECT id::bigint AS id,
                username,
                COALESCE(platform_role, 'REPORTER') AS platform_role,
                is_superuser,
                is_active
         FROM public.users_user
         WHERE id = $1
         LIMIT 1",
    )
    .bind(user_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询用户信息失败：{error}")))?
    .ok_or_else(|| PluginError::unauthorized("用户不存在或已失效。"))?;

    let is_active: bool = row.try_get("is_active").unwrap_or(false);
    if !is_active {
        return Err(PluginError::unauthorized("当前用户已被禁用。"));
    }

    let database_username: String = row.try_get("username").unwrap_or_default();
    let username = if !header_username.trim().is_empty() {
        header_username.trim().to_string()
    } else {
        database_username
    };
    let platform_role: String = row
        .try_get("platform_role")
        .unwrap_or_else(|_| "REPORTER".to_string());
    let is_superuser: bool = row.try_get("is_superuser").unwrap_or(false);

    Ok(AuthenticatedCaller {
        id: row.try_get("id").unwrap_or(user_id),
        username,
        platform_role: platform_role.trim().to_ascii_uppercase(),
        is_superuser,
        is_active,
    })
}

pub async fn load_plugin_access_policy(pool: &PgPool) -> Result<PluginAccessPolicy, PluginError> {
    let row = sqlx::query(
        "SELECT allowed_roles, allowed_user_ids, action_permissions
         FROM public.plugin_system_installedplugin
         WHERE plugin_id = $1
         LIMIT 1",
    )
    .bind(PLUGIN_ID)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库插件访问策略失败：{error}")))?;

    Ok(match row {
        Some(record) => {
            let allowed_roles: Value = record
                .try_get("allowed_roles")
                .unwrap_or_else(|_| Value::Array(Vec::new()));
            let allowed_user_ids: Value = record
                .try_get("allowed_user_ids")
                .unwrap_or_else(|_| Value::Array(Vec::new()));
            let action_permissions: Value = record
                .try_get("action_permissions")
                .unwrap_or_else(|_| Value::Object(Default::default()));
            parse_access_policy(&allowed_roles, &allowed_user_ids, &action_permissions)
        }
        None => PluginAccessPolicy::default(),
    })
}

pub async fn load_platform_matrix_override(
    pool: &PgPool,
    action: &str,
) -> Result<Option<String>, PluginError> {
    let config: Option<Value> = sqlx::query_scalar(
        "SELECT config FROM public.platform_config_platformconfig ORDER BY id ASC LIMIT 1",
    )
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询平台权限矩阵失败：{error}")))?;
    Ok(config
        .as_ref()
        .and_then(|value| value.pointer(&format!("/permission_matrix/{action}")))
        .and_then(Value::as_str)
        .map(|role| role.trim().to_ascii_uppercase())
        .filter(|role| !role.is_empty()))
}

pub async fn authenticate_http_caller(
    pool: &PgPool,
    headers: &HeaderMap,
    expected_token: &str,
) -> Result<AuthenticatedCaller, PluginError> {
    verify_proxy_token_if_configured(headers, expected_token)?;
    let user_id = extract_header_user_id(headers)
        .ok_or_else(|| PluginError::unauthorized("未认证或缺少用户身份请求头 x-tasknexus-user-id。"))?;
    let header_username = extract_header_username(headers);
    let caller = load_active_caller(pool, user_id, &header_username).await?;
    let policy = load_plugin_access_policy(pool).await?;
    if !evaluate_plugin_access(&caller, &policy) {
        return Err(PluginError::forbidden("当前用户无权访问知识库插件。"));
    }
    Ok(caller)
}

pub async fn authenticate_mcp_caller(
    pool: &PgPool,
    headers: &HeaderMap,
    expected_token: &str,
) -> Result<AuthenticatedCaller, PluginError> {
    verify_internal_token(headers, expected_token)?;
    let user_id = extract_header_user_id(headers)
        .ok_or_else(|| PluginError::unauthorized("MCP 调用缺少用户身份请求头 x-tasknexus-user-id。"))?;
    let header_username = extract_header_username(headers);
    let caller = load_active_caller(pool, user_id, &header_username).await?;
    let policy = load_plugin_access_policy(pool).await?;
    if !evaluate_plugin_access(&caller, &policy) {
        return Err(PluginError::forbidden("当前用户无权访问知识库插件。"));
    }
    Ok(caller)
}

pub async fn resolve_service_caller(
    pool: &PgPool,
    headers: &HeaderMap,
    payload: &Value,
) -> Result<AuthenticatedCaller, PluginError> {
    let user_id = extract_header_user_id(headers)
        .or_else(|| {
            payload.get("user_id").and_then(|value| {
                value
                    .as_i64()
                    .or_else(|| value.as_str().and_then(|text| text.trim().parse::<i64>().ok()))
            })
        })
        .filter(|value| *value > 0)
        .ok_or_else(|| PluginError::unauthorized("服务调用缺少有效的用户身份标识。"))?;
    let header_username = extract_header_username(headers);
    let caller = load_active_caller(pool, user_id, &header_username).await?;
    let policy = load_plugin_access_policy(pool).await?;
    if !evaluate_plugin_access(&caller, &policy) {
        return Err(PluginError::forbidden("当前用户无权访问知识库插件。"));
    }
    Ok(caller)
}

pub async fn verify_project_exists(pool: &PgPool, project_id: i32) -> Result<(), PluginError> {
    let exists: bool =
        sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM public.projects_project WHERE id = $1)")
            .bind(i64::from(project_id))
            .fetch_one(pool)
            .await
            .map_err(|error| PluginError::internal(format!("查询项目失败：{error}")))?;
    if !exists {
        return Err(PluginError::not_found("所属项目不存在。"));
    }
    Ok(())
}

pub async fn require_platform_permission(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    action: &str,
) -> Result<(), PluginError> {
    let policy = load_plugin_access_policy(pool).await?;
    let matrix_override = load_platform_matrix_override(pool, action).await?;
    evaluate_action_permission(
        caller,
        &caller.platform_role,
        action,
        &policy,
        matrix_override.as_deref(),
    )
}

pub async fn require_project_action(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    project_id: i32,
    action: &str,
) -> Result<(), PluginError> {
    verify_project_exists(pool, project_id).await?;
    let effective_role = if caller.is_platform_owner() {
        "OWNER".to_string()
    } else {
        sqlx::query_scalar::<_, String>(
            "SELECT role FROM public.projects_projectmember WHERE project_id = $1 AND user_id = $2 LIMIT 1",
        )
        .bind(i64::from(project_id))
        .bind(caller.id)
        .fetch_optional(pool)
        .await
        .map_err(|error| PluginError::internal(format!("校验项目权限失败：{error}")))?
        .ok_or_else(|| PluginError::forbidden("当前用户不是目标项目成员，无权执行该操作。"))?
    };

    let policy = load_plugin_access_policy(pool).await?;
    let matrix_override = load_platform_matrix_override(pool, action).await?;
    evaluate_action_permission(
        caller,
        &effective_role,
        action,
        &policy,
        matrix_override.as_deref(),
    )
}

pub async fn list_user_project_ids(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    action: &str,
) -> Result<HashSet<i32>, PluginError> {
    if caller.is_platform_owner() {
        let project_ids: Vec<i32> =
            sqlx::query_scalar("SELECT id::int4 FROM public.projects_project")
                .fetch_all(pool)
                .await
                .map_err(|error| PluginError::internal(format!("查询项目列表失败：{error}")))?;
        return Ok(project_ids.into_iter().collect());
    }

    let policy = load_plugin_access_policy(pool).await?;
    if action.starts_with("knowledge.") && !evaluate_plugin_access(caller, &policy) {
        return Ok(HashSet::new());
    }
    let matrix_override = load_platform_matrix_override(pool, action).await?;
    let rows = sqlx::query(
        "SELECT project_id::int4 AS project_id, role
         FROM public.projects_projectmember
         WHERE user_id = $1",
    )
    .bind(caller.id)
    .fetch_all(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询项目成员权限失败：{error}")))?;

    let mut allowed = HashSet::new();
    for row in rows {
        let project_id: i32 = row.try_get("project_id").unwrap_or_default();
        let role: String = row.try_get("role").unwrap_or_default();
        if evaluate_action_permission(caller, &role, action, &policy, matrix_override.as_deref())
            .is_ok()
        {
            allowed.insert(project_id);
        }
    }
    Ok(allowed)
}

pub async fn load_dataset_access_meta(
    pool: &PgPool,
    dataset_id: Uuid,
) -> Result<DatasetAccessMeta, PluginError> {
    let row = sqlx::query(
        "SELECT id, project_id, permission, is_shared, created_by_id::bigint AS created_by_id
         FROM public.knowledge_dataset
         WHERE id = $1
         LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("知识库不存在。"))?;

    Ok(DatasetAccessMeta {
        id: row.try_get("id").unwrap_or(dataset_id),
        project_id: row.try_get("project_id").unwrap_or_default(),
        permission: row.try_get("permission").unwrap_or_default(),
        is_shared: row.try_get("is_shared").unwrap_or(false),
        created_by_id: row.try_get("created_by_id").unwrap_or_default(),
    })
}

pub async fn can_view_dataset(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    meta: &DatasetAccessMeta,
    viewable_projects: &HashSet<i32>,
) -> Result<bool, PluginError> {
    if caller.is_platform_owner() || meta.created_by_id == caller.id {
        return Ok(true);
    }
    let has_any_viewable = !viewable_projects.is_empty();
    let in_project = viewable_projects.contains(&meta.project_id);
    if meta.permission == "only_me" {
        return Ok(false);
    }
    if meta.permission == "partial_members" {
        let explicit: bool = sqlx::query_scalar(
            "SELECT EXISTS(
                 SELECT 1 FROM public.knowledge_dataset_permission
                 WHERE dataset_id = $1 AND user_id = $2
             )",
        )
        .bind(meta.id)
        .bind(caller.id)
        .fetch_one(pool)
        .await
        .map_err(|error| PluginError::internal(format!("校验知识库成员权限失败：{error}")))?;
        if explicit {
            return Ok(true);
        }
        return Ok(meta.is_shared && has_any_viewable);
    }
    Ok(in_project || (meta.is_shared && has_any_viewable))
}

pub async fn can_manage_dataset(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    meta: &DatasetAccessMeta,
    manageable_projects: &HashSet<i32>,
) -> Result<bool, PluginError> {
    if caller.is_platform_owner() || meta.created_by_id == caller.id {
        return Ok(true);
    }
    if !manageable_projects.contains(&meta.project_id) {
        return Ok(false);
    }
    if meta.permission == "only_me" {
        return Ok(false);
    }
    if meta.permission == "partial_members" {
        let explicit: bool = sqlx::query_scalar(
            "SELECT EXISTS(
                 SELECT 1 FROM public.knowledge_dataset_permission
                 WHERE dataset_id = $1 AND user_id = $2
             )",
        )
        .bind(meta.id)
        .bind(caller.id)
        .fetch_one(pool)
        .await
        .map_err(|error| PluginError::internal(format!("校验知识库管理权限失败：{error}")))?;
        return Ok(explicit);
    }
    Ok(true)
}

pub async fn require_dataset_view(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    dataset_id: Uuid,
) -> Result<DatasetAccessMeta, PluginError> {
    let meta = load_dataset_access_meta(pool, dataset_id).await?;
    let viewable_projects = list_user_project_ids(pool, caller, "knowledge.view").await?;
    if !can_view_dataset(pool, caller, &meta, &viewable_projects).await? {
        return Err(PluginError::forbidden("没有访问该知识库的权限。"));
    }
    Ok(meta)
}

pub async fn require_dataset_manage(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    dataset_id: Uuid,
) -> Result<DatasetAccessMeta, PluginError> {
    let meta = load_dataset_access_meta(pool, dataset_id).await?;
    let manageable_projects = list_user_project_ids(pool, caller, "knowledge.manage").await?;
    if !can_manage_dataset(pool, caller, &meta, &manageable_projects).await? {
        return Err(PluginError::forbidden("没有管理该知识库的权限。"));
    }
    Ok(meta)
}
